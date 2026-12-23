"""Generate tables, figures and the report from measured artifacts."""
import json
import importlib.metadata
import platform
import sys
import os
import hashlib

import numpy as np
import torch

from ablations import experiments,ablation_run,compare_f1
from artifacts import export_run, main_experiments, main_run, read
from calibration import run as calibrate
from data import CLASSES, DEFAULT_DATA, ROOT, load_arrays
from explain import run as explain, paired
from infer import run as infer
from evaluation import REFERENCE_TOLERANCE, metrics, reference_deltas, within_tolerance
from plotting import (exploration, training_and_confusion,
                      calibration_figures, data_curve)
from verify import check,data_order_probe,recovery_check

KEYS=['acc','bacc','macro_f1','auc_ovr','auc_mel','ece']


def processor_name():
    if sys.platform=='win32':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor()


def meanstd(values):
    values=np.asarray(values)
    return f'{values.mean():.4f} ± {values.std(ddof=0):.4f}'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def display(name):
    return 'ViT' if name == 'vit' else name.upper()


def evaluate_main():
    result_root=ROOT/'results'
    result_root.mkdir(exist_ok=True)
    environment=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                     processor=processor_name(),logical_cpus=os.cpu_count(),torch_threads=8,
                     torch_build=torch.__config__.show(),
                     packages={p:importlib.metadata.version(p) for p in
                               ['torch','torchvision','numpy','scikit-learn','Pillow','matplotlib','scipy','psutil']})
    (result_root/'environment.json').write_text(json.dumps(environment,indent=2))
    manifest=read(ROOT/'references/dataset_manifest.json')
    raw_data=DEFAULT_DATA.read_bytes()
    integrity=dict(bytes=len(raw_data),md5=hashlib.md5(raw_data).hexdigest(),
                   sha256=hashlib.sha256(raw_data).hexdigest(),official_md5=manifest['md5'],
                   source=manifest['source'])
    integrity['matches_official_md5']=integrity['md5']==manifest['md5']
    (result_root/'01_pipeline').mkdir(exist_ok=True)
    (result_root/'01_pipeline'/'data_integrity.json').write_text(json.dumps(integrity,indent=2))
    (result_root/'01_pipeline'/'data_order_probe.json').write_text(json.dumps(data_order_probe(),indent=2))
    if not integrity['matches_official_md5']:
        raise ValueError('Data checksum differs from the official course file')
    records, calibration, margins = {}, {}, []
    for entry in main_experiments():
        name, model, seed = entry['name'], entry['model_name'], entry['seed']
        run_dir = main_run(model, seed)
        saved = result_root/'02_main'/name
        export_run(run_dir, saved)
        records.setdefault(model, []).append(read(saved/'metrics.json'))
        checkpoint = run_dir/'best.pt'
        submitted = ROOT/'preds'/f'{name}.csv'
        infer(checkpoint, out=submitted)
        check(checkpoint, saved, submitted)
        calibration.setdefault(model, []).append(calibrate(checkpoint, saved/'calibration.json'))
        history = read(saved/'training_history.json')
        best, second = sorted(history, key=lambda r: float(r['val_macro_f1']), reverse=True)[:2]
        margins.append(dict(run=name, best_epoch=int(best['epoch']), second_epoch=int(second['epoch']),
                            validation_peak_margin=float(best['val_macro_f1'])-float(second['val_macro_f1'])))
    exploration()
    training_and_confusion(records)
    calibration_figures(calibration)
    (result_root/'01_pipeline'/'validation_peak_margins.json').write_text(json.dumps(margins,indent=2))
    (result_root/'01_pipeline'/'recovery_check.json').write_text(json.dumps(recovery_check(main_run('mlp',0)),indent=2))
    return records


def generate():
    records = evaluate_main()
    result_root=ROOT/'results'
    ablation={}
    for entry in experiments():
        name=entry['name']
        run_dir=ablation_run(entry)
        saved=result_root/'03_ablations'/name
        export_run(run_dir,saved)
        ablation[name]=read(saved/'metrics.json')
    data_curve(records,ablation)
    compare_f1(records,ablation)
    attribution=ROOT/'figures'/'08_attribution'
    for model in ('cnn','vit'):
        explain(main_run(model,0)/'best.pt',attribution)
    paired(main_run('cnn',0)/'best.pt',main_run('vit',0)/'best.pt',attribution)
    no_position_entry=next(e for e in experiments() if e['name']=='no_position_vit')
    explain(ablation_run(no_position_entry)/'best.pt',ROOT/'figures'/'09_no_position')
    from position_check import check as check_position
    check_position(main_run('vit',0)/'best.pt',
                   ablation_run(no_position_entry)/'best.pt',
                   result_root/'03_ablations'/'position_equivariance.json')
    render_documents()


def render_documents():
    """Read the same per-run exports with or without local checkpoints."""
    records, calibration = {}, {}
    for entry in main_experiments():
        folder = ROOT/'results/02_main'/entry['name']
        model = entry['model_name']
        records.setdefault(model, []).append(read(folder/'metrics.json'))
        calibration.setdefault(model, []).append(read(folder/'calibration.json'))
    ablation = {e['name']: read(ROOT/'results/03_ablations'/e['name']/'metrics.json')
                for e in experiments()}
    manifests={m:read(ROOT/'figures/08_attribution'/f'{m}_manifest.json') for m in ('cnn','vit')}
    reviewed=write_report(records,calibration,ablation,manifests)
    from discussion import write
    write(ROOT,records,calibration,ablation,reviewed)


def diagnostic_notes(pipeline):
    """Only describe cross-checks if they refer to the submitted weights."""
    path = pipeline/'reference_diagnosis.json'
    if not path.exists():
        return []
    diag = read(path)
    rows = diag['checkpoint_comparison']
    for entry in main_experiments():
        name = entry['name']
        digest = (ROOT/'results/02_main'/name/'checkpoint_sha256.txt').read_text().strip()
        if rows.get(name, {}).get('checkpoint_sha256') != digest:
            return ['当前权重与原诊断记录不同，需重新运行 `reference_audit.py --diagnose`。']
    error = max(row['metric_max_abs_diff'] for row in rows.values())
    same = sum(row['probability_max_abs_diff'] == 0 and row['val_f1_delta'] == 0
               and row['confusion_equal'] for row in rows.values())
    notes = [f"**同一权重能否得到同一预测？** 用课程包的模型、预处理和评价函数重新载入本地权重。[交叉核验](results/01_pipeline/reference_diagnosis.json)中，{same}/9 组的验证 macro-F1、测试概率和混淆矩阵完全一致，六项测试指标最大绝对差为 {error:.2g}。这能检查本地推理和算分，发布包未附教师权重。"]
    replay = pipeline/'reference_vit_s2_cpu.json'
    if replay.exists():
        run = read(replay)
        check = run.get('comparison', {})
        if (check.get('checkpoint_sha256') == rows['vit_s2']['checkpoint_sha256']
                and run.get('source_sha256') == diag['source_sha256']):
            notes.append(f"**ViT 的训练是否一致？** 在 Python {run['python'].split()[0]} 中调用课程包的 ViT 和训练函数，重跑种子 2。训练复用四个 worker，验证与测试在主进程读取。[{check['epochs_compared']} 轮对照](results/01_pipeline/reference_vit_s2_cpu.json)中，损失或验证 F1 打印至四位小数时有 {len(check['mismatched_epochs_4dp'])} 轮不同。最佳检查点的 {check['state_tensors']} 个张量中有 {len(check['changed_state_tensors'])} 个数值不同。重跑测试 macro-F1 为 {run['macro_f1']:.6f}，与发布值相差 {check['published_f1_delta']:+.6f}。")
    probes = diag['thread_probe']
    counts = '、'.join(f"{display(m)} {p['changed_weights']:,} 个" for m,p in probes.items())
    repeats = sum(p['repeat8_exact'] for p in probes.values())
    other = pipeline/'reference_mlp_s2_cpu_threads24.json'
    if other.exists():
        notes.append(f"**计算线程能否改变训练？** 固定种子 2 的初始权重和训练集前 128 张图，关闭增强，只做一次 AdamW 更新。8 线程重复时 {repeats}/3 组完全一致。改用 24 线程后，更新值不同的参数数目分别为 {counts}。[另一次 24 线程完整训练](results/01_pipeline/reference_mlp_s2_cpu_threads24.json)的 MLP 种子 2 测试 F1 为 {read(other)['macro_f1']:.6f}，仍超差。[PyTorch 数值精度说明](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)指出浮点运算顺序会影响结果。现有对照说明训练对计算环境有一定敏感性，教师的设备、线程设置与首次偏离轮次仍未知。")
    return notes


def extension_sections(records):
    from extensions import OUTPUT, NAME
    screen = read(OUTPUT/'screening.json')
    occ = read(OUTPUT/'occlusion.json')
    weighted = read(OUTPUT/NAME/'metrics.json')
    weights = read(OUTPUT/NAME/'config.json')['protocol']['class_weights']
    for key, row in screen['runs'].items():
        folder = OUTPUT/NAME if key == NAME else ROOT/'results/02_main'/key
        if row['checkpoint_sha256'] != (folder/'checkpoint_sha256.txt').read_text().strip():
            raise ValueError(f'Outdated threshold results for {key}. Run --stage extensions.')
    for model, row in occ['models'].items():
        if row['checkpoint_sha256'] != screen['runs'][model+'_s0']['checkpoint_sha256']:
            raise ValueError('Occlusion and screening checkpoints differ')

    def cnn_row(name, r):
        recalls = [f"{r['per_class_recall'][c]:.1%}" for c in (3, 4, 5)]
        return [name, r['best_epoch'], f"{r['acc']:.2%}", f"{r['macro_f1']:.4f}",
                *recalls, f"{r['auc_mel']:.4f}", f"{r['ece']:.4f}"]

    original = records['cnn'][0]
    diff = screen['weighted_minus_cnn_s0']
    lo, hi = diff['ci95']
    weight_text = f"""### 逆频率加权能改善小类召回吗？

另训一个种子 0 的 CNN，沿用 40 轮、0.1 标签平滑和验证 macro-F1 选轮规则。只把交叉熵的类别权重改为 7007 / (7 × 该类训练样本数)。df、mel、nv 权重依次为 {weights[3]:.2f}、{weights[4]:.2f}、{weights[5]:.2f}。两组都按同一验证集选择最佳轮次，表中指标均取自同一测试集。

{table(['CNN','最佳轮','准确率','Macro-F1','df 召回','mel 召回','nv 召回','mel AUC','ECE'], [cnn_row('原始',original), cnn_row('加权',weighted)])}

加权相对原始模型的 macro-F1 变化为 {diff['delta']:+.4f}，按真值分层的 5,000 次配对重采样给出 95% 区间 [{lo:+.4f}, {hi:+.4f}]。固定两个检查点，区间只反映图像抽样变化。仅做一次训练对照，不纳入九组复现核对。[加权记录](results/04_extensions/weighted_cnn_s0/) · [配对统计](results/04_extensions/screening.json)"""

    rows = []
    for name in records:
        group = [screen['runs'][f'{name}_s{s}'] for s in range(3)]
        for setting in ['fixed','test']:
            points = [r[setting] for r in group]
            rows.append([display(name), '0.5' if setting == 'fixed' else '验证集选择',
                         *[meanstd([p[k] for p in points]) for k in ('sensitivity','specificity')],
                         *[f"{np.mean([p[k] for p in points]):.1f}" for k in
                           ('false_negatives','false_positives','flagged')]])
    threshold_text = f"""### 少漏检需要多标记多少张图？

对每个模型和种子分别选择验证集敏感度达到 90% 的最高阈值。将 {screen['validation_positives']} 张 mel 的原始概率从高到低排列，取第 {int(np.ceil(screen['target']*screen['validation_positives']))} 个值，同分全部纳入。90% 是本次对照设定。测试时固定该阈值，统计 {screen['test_size']:,} 张图中的漏检、误报及判为阳性的总数。敏感度和特异度为三种子均值 ± 标准差，张数为三种子均值。

{table(['模型','阈值','敏感度','特异度','漏检','误报','阳性总数'], rows)}

[逐种子阈值与计数](results/04_extensions/screening.json)中保留各模型验证结果。这里根据 mel 概率判阳性，与按七分类最高置信度转交样本的规则不同。"""

    def point(model, fill, control):
        row = occ['models'][model][fill]['top_minus_'+control]
        return f"{100*row['mean']:+.2f}"

    mask_text = f"""### 遮挡热区与遮挡其他位置有什么差别？

在全部 {occ['count']:,} 张验证图上固定种子 0 的权重和原预测类别。把 7×7 网格中响应最高的 9 格映射到输入的 9 个 4×4 区域，同值时随机打破并列。分别用黑色或高斯模糊图的对应像素替换（核宽 9，σ=2 像素）。对照区域等面积，取中心 3×3 格、5 次随机抽取的均值，以及热点掩码水平、垂直和双向翻转的均值。翻转保留形状与各格距中心的距离。

![热点遮挡与等面积对照的概率降幅差](figures/10_occlusion.png)

横轴为热区遮挡造成的原预测类别概率降幅减去对照降幅，单位为百分点。正值表示热区影响较大。误差线按图像配对重采样 5,000 次，取 95% 百分位区间。比较不同遮挡方式仅作探索。[原始降幅与区间](results/04_extensions/occlusion.json)

模糊热区相对随机区域的额外降幅为 CNN {point('cnn','blur','random')}、ViT {point('vit','blur','random')} 个百分点。换成同形状的翻转对照后分别为 {point('cnn','blur','flipped')} 和 {point('vit','blur','flipped')} 个百分点。相对中央遮挡则分别为 {point('cnn','blur','center')} 和 {point('vit','blur','center')} 个百分点。黑色填充时 CNN 的结果发生反转，详见[讨论第 2 题](analysis.md)。"""
    return threshold_text, mask_text, weight_text


def write_report(records,calibration,ablation,manifests):
    threshold_text, mask_text, weight_text = extension_sections(records)
    reference=read(ROOT/'references/baseline_scores.json')
    environment=read(ROOT/'results/environment.json')
    packages=environment['packages']
    integrity=read(ROOT/'results/01_pipeline/data_integrity.json')
    arrays=load_arrays(DEFAULT_DATA)
    means={model:{key:np.mean([r[key] for r in rows]) for key in KEYS} for model,rows in records.items()}
    majority_probs=np.zeros((len(arrays['test_y']),7)); majority_probs[:,5]=1.
    majority=metrics(majority_probs,arrays['test_y'])
    class_names=['光化性角化病及表皮内癌','基底细胞癌','良性角化病','皮肤纤维瘤',
                 '黑色素瘤','黑色素细胞痣','血管性病变']
    class_table=table(['索引','缩写','类别','训练','验证','测试'],
                      [[i,CLASSES[i],class_names[i]]+[int((arrays[f'{split}_y']==i).sum())
                                                     for split in ('train','val','test')] for i in range(7)])
    main_table=table(['模型','Accuracy','Balanced acc','Macro-F1','AUC OvR','AUC mel','ECE'],
                     [[display(model)]+[meanstd([r[k] for r in rows]) for k in KEYS] for model,rows in records.items()]+
                     [['全部预测 nv']+[f'{majority[k]:.4f}' for k in KEYS]])
    recall_table=table(['模型']+CLASSES,[[display(model)]+[meanstd([r['per_class_recall'][c] for r in rows]) for c in range(7)] for model,rows in records.items()])
    reproduction=[]
    failures=[]
    deltas = {}
    class_gaps = {}
    for model in ('mlp','cnn','vit'):
        rows=[]
        for seed,result in enumerate(records[model]):
            target=reference[model]['seeds'][str(seed)]
            delta = reference_deltas(result, reference)
            deltas[f'{model}_s{seed}'] = delta
            df1, dacc = delta['macro_f1'], delta['acc']
            passed = within_tolerance(delta)
            if not passed:
                failures.append(f'{model}_s{seed}')
            rows.append([seed,f"{result['macro_f1']:.4f} / {result['acc']:.4f}",
                         f"{target['macro_f1']:.4f} / {target['acc']:.4f}",f'{df1:+.4f} / {dacc:+.4f}',
                         '通过' if passed else '超差'])
        reproduction.append(f'### {display(model)}\n\n'+table(['种子','实测 F1 / acc','发布参考 F1 / acc','差值 F1 / acc','±0.015'],rows))
        matrices = np.asarray([r['confusion'] for r in records[model]])
        f1 = 2 * matrices.diagonal(axis1=1, axis2=2) / (matrices.sum(1) + matrices.sum(2))
        np.testing.assert_allclose(f1.mean(1), [r['macro_f1'] for r in records[model]], atol=1e-12, rtol=0)
        class_gaps[model] = (f1.mean(0) - reference[model]['per_class_recall_mean']).tolist()
    gap_table = table(['三种子平均 F1 差值', *CLASSES],
                      [[display(m), *[f'{v:+.4f}' for v in gaps]] for m, gaps in class_gaps.items()])
    runtime_rows=[]
    for model,rows in records.items():
        epoch_seconds=[]
        for seed in (0,1,2):
            history=read(ROOT/'results'/'02_main'/f'{model}_s{seed}'/'training_history.json')
            epoch_seconds.append(float(history[-1]['seconds'])/len(history))
        memory_values=[read(ROOT/'results'/'02_main'/f'{model}_s{s}'/'memory.json')['peak_rss_bytes']/2**20 for s in range(3)]
        runtime_rows.append([display(model),f"{rows[0]['params']:,}",meanstd(epoch_seconds),
                             meanstd([r['seconds'] for r in rows]),
                             meanstd(memory_values)])
    calibration_rows=[]
    for model,rows in calibration.items():
        calibration_rows.append([display(model),meanstd([r['temperature'] for r in rows]),
                                 meanstd([r['raw']['ece'] for r in rows]),meanstd([r['scaled']['ece'] for r in rows]),
                                 meanstd([r['raw_selective']['coverage_below_10pct'] for r in rows]),
                                 meanstd([r['raw_selective']['risk_at_80pct'] for r in rows])])
    clinical_rows=[]
    for model,rows in calibration.items():
        clinical_rows.append([display(model),meanstd([r['melanoma_raw']['sensitivity'] for r in rows]),
                              meanstd([r['melanoma_raw']['specificity'] for r in rows]),
                              meanstd([r['melanoma_scaled']['sensitivity'] for r in rows]),
                              meanstd([r['melanoma_scaled']['specificity'] for r in rows])])
    throughput=[]
    for model in records:
        inference = [read(ROOT/'preds'/f'{model}_s{s}.metrics.json') for s in range(3)]
        values = [row['images_per_second'] for row in inference]
        devices = sorted({row['device'] for row in inference})
        throughput.append([display(model),meanstd(values),f"{','.join(devices)}，batch=256，含图像预处理"])
    baseline_note=[]
    pipeline=ROOT/'results/01_pipeline'
    if (pipeline/'reference_first_epochs.json').exists():
        checks=read(pipeline/'reference_first_epochs.json')['rows']
        matches=sum(row['match'] for row in checks.values())
        baseline_note.append(f"使用课程模型、训练函数和四个非持久训练 worker 复核首轮，{matches}/{len(checks)} 组的训练损失（打印至四位小数）、验证准确率和验证 macro-F1 与当时的训练记录一致。首轮处于线性预热期，检查只用训练集和验证集。[首轮核对记录](results/01_pipeline/reference_first_epochs.json)用于检查初始化、增强顺序与首轮更新，不能覆盖后续 39 轮。")
    original_check=pipeline/'reference_unmodified_comparison.json'
    if original_check.exists():
        check=read(original_check)
        run = records['mlp'][2]
        if (check['original_macro_f1'] != run['macro_f1'] or check['original_acc'] != run['acc']):
            baseline_note.append("当前 MLP 种子 2 与原脚本存档结果不同，需重新比对训练日志。")
        else:
            baseline_note.append(f"另用原始 `baselines.py` 完整运行 MLP 种子 2（CPU，8 线程）。[逐轮对照](results/01_pipeline/reference_unmodified_comparison.json)显示，40 轮打印损失、验证 F1、最终混淆矩阵及六项测试指标均与当时的训练记录一致。原脚本测试 F1 为 {check['original_macro_f1']:.6f}，与发布值相差 {check['published_f1_delta']:+.6f}。[Python 3.12 对照](results/01_pipeline/reference_mlp_s2_cpu_py312.json)也得到相同的测试 F1。")
    baseline_note.extend(diagnostic_notes(pipeline))
    ablation_rows=[]
    for name,result in ablation.items():
        ablation_rows.append([name,f"{result['acc']:.4f}",f"{result['macro_f1']:.4f}",result['params'],f"{result['seconds']:.1f}"])
    contrasts=read(ROOT/'results/03_ablations/f1_contrasts.json')
    comparisons=[]
    for key,row in contrasts['mean_over_seeds'].items():
        lo,hi=row['ci95']
        comparisons.append([' − '.join(display(m) for m in key.split('-')),
                            f"{row['delta']:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]"])
    transfer=[]
    for model,rows in calibration.items():
        cutoffs=[r['validation_cutoff'] for r in rows]
        stats=[meanstd([c[k] for c in cutoffs]) if all(c[k] is not None for c in cutoffs)
               else '无可用阈值' for k in ('threshold','coverage','risk')]
        transfer.append([display(model),*stats,
                         f"{sum(c['risk'] is not None and c['risk']<.1 for c in cutoffs)}/3"])
    masks=read(ROOT/'results/03_ablations/mask_contrasts.json')
    center=masks['mask_center_cnn']
    border=masks['mask_border_cnn']
    train_devices=', '.join(sorted({r['device'] for rows in records.values() for r in rows}))
    figures=[]
    groups=dict(correct_high='高置信正确', correct_low='低置信正确', wrong='错误')
    notes_path=ROOT/'attribution_notes.md'
    notes=notes_path.read_text(encoding='utf-8') if notes_path.exists() else ''
    sections=notes.split('## ')
    review_path=ROOT/'results/visual_review.json'
    hashes=read(review_path)['image_sha256'] if review_path.exists() else {}
    for_review=[]
    def reviewed(path):
        return hashes.get(path)==hashlib.sha256((ROOT/path).read_bytes()).hexdigest()

    for model in ('cnn','vit'):
        figures.append(f'### {display(model)}：六个案例\n')
        for record in manifests[model]:
            index=record['index']
            path='figures/08_attribution/'+record['figure']
            section=next((block for block in sections if block.startswith(display(model))), '')
            line=next((line for line in section.splitlines() if line.startswith(f'| {index} |')), '')
            observation=line.split('|')[3].strip() if line and reviewed(path) else ''
            if not observation:
                for_review.append(path)
            figures.append(f"**测试图 {index} · {groups[record['group']]}**　{CLASSES[record['true']]} → {CLASSES[record['pred']]}，置信度 {record['confidence']:.4f}，原始网格极差 {record['grid_span']:.3g}。\n\n"
                           f"![{display(model)} test {index}]({path})\n\n{observation}\n")
    paired_cases=read(ROOT/'figures/08_attribution/paired_manifest.json')
    position_cases=read(ROOT/'figures/09_no_position/vit_manifest.json')
    paired_links='、'.join(f"[{r['index']}](figures/08_attribution/{r['figure']})" for r in paired_cases)
    position_links='、'.join(f"[{r['index']}](figures/09_no_position/{r['figure']})" for r in position_cases)
    for folder,cases in [('08_attribution',paired_cases),('09_no_position',position_cases)]:
        for case in cases:
            path=f"figures/{folder}/{case['figure']}"
            if not reviewed(path):
                for_review.append(path)
    visual_note=('当前图像与归档版不同，需重新核对[逐图记录](attribution_notes.md)。' if for_review else
                 '按[逐图记录](attribution_notes.md)中的目视标准，两种模型各有 2 张粗略重合、2 张部分重合、2 张热点偏离。12 张图对应 11 个不同样本，449 号在两组都出现。')
    zero=read(ROOT/'figures'/'08_attribution'/'cnn_zero_input_check.json')
    position_test=read(ROOT/'results/03_ablations/position_equivariance.json')
    risks={m:np.mean([r['raw_selective']['risk_at_80pct'] for r in rows]) for m,rows in calibration.items()}
    loader_check=ROOT/'results/01_pipeline/loader_equivalence.json'
    loader_note=''
    if loader_check.exists():
        trace=read(loader_check)
        loader_note=f"加载测试耗时从 {trace['reference_seconds']:.2f} 秒降至 {trace['reused_seconds']:.2f} 秒。"
    text=f'''# Assignment 5：皮肤镜七分类与归因

在相同的 40 轮训练协议下，CNN 和 ViT 的平均 macro-F1 分别为 **{means['cnn']['macro_f1']:.4f}** 和 **{means['vit']['macro_f1']:.4f}**，MLP 为 {means['mlp']['macro_f1']:.4f}。两种空间模型的差距小于各自的种子标准差。黑色素瘤仍是主要难点，CNN 和 ViT 的七分类召回率分别为 {np.mean([r['per_class_recall'][4] for r in records['cnn']]):.1%} 和 {np.mean([r['per_class_recall'][4] for r in records['vit']]):.1%}。

按讲义第 2.5 节逐种子核对，**{9-len(failures)}/9 组**同时满足准确率与 macro-F1 容差。下文保留所有种子的结果。[四题讨论](analysis.md)给出结构比较、热图判读、漏检代价和下一次实验设计。

## 总体设计与复现

数据采用课程提供的 DermaMNIST 固定划分（7007/1003/2005），输入为 28×28 RGB，7 类，数据许可为CC BY-NC 4.0。仅使用训练集统计量 mean=(0.7631,0.5381,0.5614)、std=(0.1366,0.1543,0.1692)。训练、验证、测试保持分离，验证集负责选 epoch、拟合温度和确定阈值，测试集只用于最终评价。

数据文件为{integrity['bytes']:,}字节，MD5为{integrity['md5']}，与[MedMNIST官方数据描述](https://raw.githubusercontent.com/MedMNIST/MedMNIST/main/medmnist/info.py){'一致' if integrity['matches_official_md5'] else '不一致，需核查输入文件'}。核验记录见results/01_pipeline/data_integrity.json。

在仓库根目录执行以下命令。

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r assignment5/requirements.txt
python assignment5/main.py --stage all
python assignment5/main.py --stage infer
```

数据文件和权重保留在本机。数据路径、虚拟环境和分阶段命令见[复现说明](README.md)。`--stage all` 包含九组主实验、13 组消融、一次加权对照、推理、校准、归因和报告生成；完整且可加载的运行会复用。实验配置和训练历史见 [results](results/)。

MLP：2352→256→256→7，前两层使用 BN1d 和 ReLU；加宽对照 hidden=512。CNN：stem 3→48，stage1 48→48 后池化，stage2 48→96→96 后池化，stage3 96→192→192，卷积均为 3×3+BN2d+ReLU，末层为 7×7，GAP 后接分类器。ViT：patch=4、49 patch+1 CLS、维度128、4层4头、MLP ratio=2、可学习位置编码、CLS→LayerNorm→Linear。结构定义沿用课程发布的baselines.py并标明来源，训练管线、独立推理和归因另行实现；主实验不使用预训练权重。

所有模型均使用 AdamW（lr=1e-3、weight_decay=0.05）、batch=128、40 epoch、3 epoch warmup+逐 step cosine、label smoothing=0.1。增强顺序为 RandomResizedCrop(28,scale=(0.7,1.0))、水平翻转、垂直翻转、ColorJitter(0.1,0.1,0.1,0.02)、ToTensor、Normalize。验证/测试无随机增强。保存验证 macro-F1 最高的 epoch。学习率未对任一模型单独搜索。

三个模型采用相同的数据增强分布。参考实现先初始化模型再迭代DataLoader，模型初始化消耗的随机数不同，因此同种子下三模型的数据顺序并非逐步配对；采样核验见results/01_pipeline/data_order_probe.json。此处保持参考实现的随机数消耗顺序，模型间比较采用三个种子的均值与波动。

随机性固定 Python、NumPy 和 PyTorch 的 seed=0/1/2；cuDNN deterministic=True、benchmark=False。主实验训练设备为 {train_devices}，CPU 关闭 AMP，CUDA 启用 AMP。独立推理固定TF32选项，以满足不同 batch size 的概率误差要求。Windows 使用4个持久 worker，并在每轮按原 DataLoader 的 base_seed 重置各 worker；三个 epoch 的全部增强张量、标签和主进程 RNG 状态逐位相同，证据见 results/01_pipeline/loader_equivalence.json。确定性验证/测试使用 num_workers=0，不改变 iterator 的主进程 seed 消耗。

## 数据探索

{class_table}

![类别分布](figures/01_data_distribution.png)

![每类三张训练样图](figures/02_class_examples.png)

nv 占训练集 {np.mean(arrays['train_y']==5):.1%}，df 仅 {np.mean(arrays['train_y']==3):.1%}，因此 accuracy 必须结合 balanced accuracy、macro-F1 和逐类召回解释。28×28 能保留大致色彩及形状，细小色素网、边界和采集伪影混合在同一像素中；归因网格更低，仅为 7×7，相邻格中心间隔 4 像素，双线性放大只改善显示。

## 复现核对

{(chr(10)*2).join(reproduction)}

{'发布参考全部在容差内。' if not failures else '超差的运行有 '+', '.join(failures)+'。各组均按验证集 macro-F1 选择训练轮次。'}

{(chr(10)*2).join(baseline_note)}

生成报告的环境使用 PyTorch {packages['torch']}、torchvision {packages['torchvision']}、NumPy {packages['numpy']}、scikit-learn {packages['scikit-learn']}、Pillow {packages['Pillow']}；Python {environment['python'].split()[0]}，系统 {environment['platform']}。CPU标识为{environment['processor']}，系统有{environment['logical_cpus']}个逻辑处理器，训练固定8个PyTorch计算线程。

课程脚本的 `per_class_recall` 调用了 `f1_score`。以 CNN 为例，发布的七个逐类值均值为 {np.mean(reference['cnn']['per_class_recall_mean']):.4f}，对应发布的 macro-F1（{reference['cnn']['mean']['macro_f1']:.4f}），与 balanced accuracy（{reference['cnn']['mean']['bacc']:.4f}）不同。本报告用混淆矩阵每行的对角元素除以该行总数复核 `recall_score`。

### 准确率接近时，哪些类别的 F1 差异最大？

按每个种子的混淆矩阵计算各类 F1，再对三个种子取均值，减去课程脚本发布的逐类 F1。七列差值的平均数等于 macro-F1 均值之差，发布值四舍五入会带来末位偏差。

{gap_table}

CNN 的 df 类 F1 差值除以 7，得到它对平均 macro-F1 差值的贡献 {class_gaps['cnn'][3]/7:+.4f}。测试集中只有 {int((arrays['test_y']==3).sum())} 张 df，占全部图像的 {np.mean(arrays['test_y']==3):.2%}。ViT 的 akiec 和 bkl 差值方向相反，平均后会部分抵消。发布文件仅给出逐类均值，无法据此把某个种子的偏差归到单一类别。[逐种子差值和逐类均值差](results/reproduction_check.json)

## 主实验

主实验按三个种子报告均值 ± 总体标准差（ddof=0）。多数类基线为固定输出。

{main_table}

多数类硬概率基线的 AUC=0.5，ECE较高，因为它以置信度1输出 nv。它的 accuracy 已达0.669，说明只看整体正确率会掩盖少数类的失误。

{recall_table}

### 结构差异有多大

{table(['模型差值','三种子平均 macro-F1 之差','图像级 95% 区间'],comparisons)}

按真值分层，对 2,005 张测试图做 [5,000 次配对 bootstrap](results/03_ablations/f1_contrasts.json)（seed=2026）。每次对所有模型和种子使用相同的重采样下标，先算各次运行的 macro-F1，再取三种子均值之差。CNN、ViT 相对 MLP 的区间都高于零，ViT 与 CNN 的区间跨零。区间固定已训练权重，反映测试图像抽样波动。重新训练的离散程度见上表的种子标准差。

![验证集训练曲线](figures/03_training_curves.png)

![混淆矩阵](figures/04_confusion_matrices.png)

混淆矩阵逐行归一化，显示三种子均值；每行的分母为该类测试样本数。所有模型的2005条逐样本概率保存于 preds，逐种子指标和40轮历史保存于 results/02_main。

### 参数、时间与内存

{table(['模型','参数量','每 epoch 秒','总秒数','采样峰值内存 MiB'],runtime_rows)}

时间采用 perf_counter，包含数据管线和验证；每轮用时取训练日志末行累计秒数除以 40，包含首轮 worker 启动。总秒数另含恢复最优权重和最终测试时间。部分早期运行与环境诊断并行，实际耗时受当时负载影响，不用它单独断言结构的计算效率。内存为每0.5秒采样的训练进程及数据worker RSS之和的最大值，采样数和范围保存在各run的memory.json；共享页会在进程间重复计数。完整config及实际耗时均保留；CPU预算按每次运行≤900秒核对。

## 独立推理、校准与弃权

检查点含 state_dict、完整结构参数、类别顺序、训练归一化常量、种子、best epoch、验证 macro-F1、数据 SHA256、实际配置和源码哈希。infer.py 只导入模型、数据和评价模块，不读取训练脚本全局变量；固定 eval()+no_grad()。构造器默认值从实际训练模块展开入检查点，权重保持不变。

{table(['模型','图像/秒','口径'],throughput)}

每个模型每个种子均核对 batch=256 与31的概率最大差<1e-6，重复CSV的MD5完全一致，证据见各 results/02_main/*/verification.json。CSV按split下标排序，列名、argmax、confidence和概率和均由 verify.py 核验。

![可靠性图](figures/05_reliability.png)

可靠性图显示 seed 0，15个等宽分箱，只连接非空箱；各箱样本数保存在 calibration.json。温度 T 通过最小化验证集 NLL 拟合，约束 T>0，随后固定 T 在测试集计算 ECE。T不改变单个样本的argmax，因此七分类准确率保持不变；跨样本的置信度排序及固定 mel 阈值的输出可改变。

{table(['模型','T','原 ECE','缩放 ECE','错误率<10%的最大覆盖率','80%覆盖率错误率'],calibration_rows)}

![风险覆盖率曲线](figures/06_risk_coverage.png)

风险曲线按未校准置信度从高到低保留样本，阴影为三个种子的±1标准差。最大覆盖率由经验累计错误率严格<10%的所有前缀中取最大值，属于该测试集上的描述，部署阈值应在独立验证数据上选定。

### 把验证集阈值直接用于测试集

对每个模型的每个种子，在验证集上选出错误率低于 10% 且覆盖率最大的原始置信度阈值。同分样本一起保留或弃权。锁定阈值后，对测试集只做一次判断。

{table(['模型','验证集所选阈值','测试覆盖率','测试错误率','错误率低于 10% 的种子数'],transfer)}

在 80% 覆盖率下，MLP、CNN 和 ViT 的平均错误率分别为 {risks['mlp']:.2%}、{risks['cnn']:.2%} 和 {risks['vit']:.2%}。两种空间模型的曲线接近，MLP 的错误率更高，与全量准确率的差距一致。按验证集选阈值后，CNN 和 ViT 的平均覆盖率分别为 {np.mean([r['validation_cutoff']['coverage'] for r in calibration['cnn']]):.2%} 和 {np.mean([r['validation_cutoff']['coverage'] for r in calibration['vit']]):.2%}。这比在测试曲线上回看 10% 错误率对应的最大覆盖率更保守。

### 黑色素瘤派生二分类

直接使用七分类输出的 prob_mel，真值为 y==4。以下敏感度和特异度采用预先固定的0.5阈值，分别报告温度缩放前后；auc_mel见主表。

{table(['模型','原敏感度','原特异度','缩放敏感度','缩放特异度'],clinical_rows)}

{threshold_text}

## 热图归因

CNN 在 `stage3` 的输出端注册前向钩子，记录全局平均池化前的特征图 A。张量钩子取得预测类别 logit 对 A 的梯度。每个通道的权重为该通道 49 个梯度的均值。按权重求和得到原始图 S，逐格取 `max(S, 0)` 得到 Grad-CAM。

ViT 将每层 4 个头的注意力矩阵取均值，与单位阵相加后除以 2，得到 B。按 `B₄ @ B₃ @ B₂ @ B₁` 连乘，取 CLS 行中对应 49 个 patch 的权重。Rollout 描述信息混合路径，不使用类别梯度。两种方法均先生成 7×7 网格，再双线性放大至 28×28，最后按图做 min-max 归一化。

CNN与ViT各取六个案例：正确样本按置信度取最高和最低各两张，错误样本取置信度最高两张。每张图从左至右为原图、热图和透明度 0.4 的叠加图。统一采用逐图 min-max 和 viridis 色图，颜色只反映图内相对强度。{visual_note}

CNN 的 GAP+Linear 提供独立恒等式：每个位置的 S 应等于该位置特征向量与预测类别线性层权重的内积除以 49。全零输入七类中的最大恒等式误差为 {max(r['identity_error'] for r in zero['per_class']):.3g}，六张实图中最大误差为 {max(r['linear_identity_max_error'] for r in manifests['cnn']):.3g}。对全部七个类别逐一检验，全零标准化输入的CAM空间范围最大为 {zero['max_zero_cam_range']:.6f}，消除BN的running_mean和beta偏置后最大范围为 {zero['max_controlled_range']:.6f}；见[逐类对照](figures/08_attribution/cnn_zero_input_check.json)。该干预与独立公式检查用于区分网络边界响应和hook实现错误。单个类别在ReLU后可以恰好全零，因此保留七类结果和ReLU前的范围。

原始RGB全黑图经过归一化后为逐通道常数-mean/std，与标准化张量全零不同。七类CAM的最大空间范围为{zero['max_raw_black_cam_range']:.6f}；保持权重和BN不变，仅将卷积零填充改为复制边界后，最大范围为{zero['max_raw_black_replicated_padding_range']:.3g}。这个独立对照定位了常数输入下的边界效应。

{chr(10).join(figures)}

### 同一张图上的两种归因

以下六例均取自 CNN 组，各图并列展示叠加结果和原始 7×7 网格。点击下标查看 {paired_links}。

{'' if for_review else '1196 号图中，CNN 的热点偏离棕色区域却正确识别 bkl，ViT 的热点更贴近该区域却判为 nv。1585 号图中，两者热点位置不同，却都把 mel 判为 nv。两例说明，仅凭热点位置无法判断预测是否正确。'}

两个7×7网格统一的是显示分辨率。按卷积和池化核逐层计算，该CNN末层的理论感受野为32×32，超过输入大小；其特征高度重叠。4像素是相邻网格中心的步长，不能把每格当成只依赖独立4×4区域。ViT rollout追踪初始patch信息流，Grad-CAM则加权末层特征，两者的数值含义也不同。

{mask_text}

## 消融

{table(['实验','Accuracy','Macro-F1','参数量','总秒数'],ablation_rows)}

![训练数据量曲线](figures/07_data_curve.png)

数据量使用seed0的固定随机排列前缀，10%、25%、50%训练集彼此嵌套，100%直接复用主实验seed0；三模型使用同一组下标。每次仍训练40轮，图中为单种子结果。曲线交叉处的配对区间见[讨论第 1 题](analysis.md)。

去位置编码实验从初始化开始置零并冻结 `pos_embed`，相对完整 ViT 的 macro-F1 变化为 {contrasts['no_position-full']['delta']:+.4f}。六张 rollout 图分别为 {position_links}。

另对验证集前32张输入固定重排49个patch，检查无位置模型的置换性质：logit最大变化为{position_test['no_position_logit_max_abs_diff']:.3g}，rollout逆置换后的最大变化为{position_test['no_position_rollout_unpermuted_max_abs_diff']:.3g}；记录保存在results/03_ablations/position_equivariance.json，解释见analysis.md。

掩码在训练随机增强后应用，并在验证/测试保持相同固定区域：仅边框保留四周4像素，仅中心保留20×20区域，其余像素设为原始 RGB 零值（归一化后为-mean/std）。固定的是增强后图像的可见区域，随机裁剪仍能改变病灶相对边框的位置。掩码模型从零重新训练，区别于对完整模型做测试期遮挡；背景信息和病灶超出中心区域均可能影响该对照，结合图像解读见 analysis.md。

边框保留384/784≈49%的像素，中心保留400/784≈51%。以图像为独立单位的配对bootstrap（10000次，seed=2026），边框模型相对多数类的accuracy差为{border['accuracy_difference']:+.4f}，95%区间为[{border['bootstrap_95pct'][0]:+.4f}, {border['bootstrap_95pct'][1]:+.4f}]；中心模型相对完整 CNN 种子 0 的差为 {center['accuracy_difference']:+.4f}，95% 区间为 [{center['bootstrap_95pct'][0]:+.4f}, {center['bootstrap_95pct'][1]:+.4f}]。详见[配对计数](results/03_ablations/mask_contrasts.json)。边缘仍可能包含病灶像素，这一实验量化外围信息与标签的关联。

{weight_text}

## 数据质量、实验日志与讨论

类别不平衡使nv主导accuracy，本报告以macro-F1选模型并单列mel召回。当前npz没有患者身份或病灶ID，无法排除患者级跨划分相关性；固定测试集上的结果可能比独立患者评价乐观。标尺、墨迹与色偏保留在输入中，掩码实验和逐图归因用于检查它们与分类的关联。

完整讨论与后续实验设计见 [analysis.md](analysis.md)。以下记录影响复现的四个问题。

1. 默认CUDA推理将batch256改成31时概率最大差4.407e-4。假设为TF32和算法选择的数值误差；关闭TF32并固定确定性后，CNN冒烟差降到2.980e-7，正式九个检查点均单独复核。
2. 三轮1031样本的DataLoader追踪中，复用worker前后增强张量、标签及主进程RNG逐位一致，{loader_note}假设Windows spawn为瓶颈；复用进程并按原base_seed重播，优化后正式40轮总时间见上表。
3. 早期CNN冒烟模型的全零输入CAM范围为0.0182，独立CAM恒等式仍通过；消除BN偏移后范围归零。正式模型进一步检查全部七个类别，结果见归因节和逐类JSON。此发现修正了将空白图的非恒定响应直接归咎于hook的初始判断。
4. 早期训练在Windows反复spawn时修改data.py，旧Dataset对象缺少新增mask属性，worker报AttributeError。该未完成运行不参与统计；后续固定数据模块并使用持久worker，所有有效运行均保存40轮历史及完整检查点。

## AI使用声明与引用

使用 OpenAI Codex 辅助阅读讲义、编写和整理代码、运行训练与核验、设计阈值与遮挡对照、绘图及起草报告。图像观察由 Codex 根据导出的图片记录。初稿称 rollout 置换检查覆盖 32 张图，复查代码时发现只计算了首张图。修订后对全部 32 张图逐格核验，报告全部网格中的最大误差。

- 课程提供：Dermoscopic Classification and Attention Attribution (Assignment - 5)，2026-11-30；baselines.py、baseline_scores.json及数据README。
- Tschandl et al. (2018), HAM10000, Scientific Data 5,180161. https://doi.org/10.1038/sdata.2018.161
- Yang et al. (2023), MedMNIST v2, Scientific Data 10,41. https://doi.org/10.1038/s41597-022-01721-8
- Abnar & Zuidema (2020), Quantifying Attention Flow in Transformers. https://aclanthology.org/2020.acl-main.385/
- Selvaraju et al. (2017), Grad-CAM. https://arxiv.org/abs/1610.02391
- Guo et al. (2017), On Calibration of Modern Neural Networks. https://proceedings.mlr.press/v70/guo17a.html
- 工程规范：https://github.com/Irene-hemu/agent-standards ，固定commit见harness/CONTEXT.md。AI辅助交流：本仓库对应的Codex作业完成会话。
'''
    (ROOT/'report.md').write_text(text,encoding='utf-8')
    comparison = dict(failed_runs=failures, tolerance=REFERENCE_TOLERANCE, deltas=deltas,
                      mean_f1_delta_by_class={m: dict(zip(CLASSES, gaps)) for m, gaps in class_gaps.items()})
    (ROOT/'results'/'reproduction_check.json').write_text(json.dumps(comparison, indent=2))
    return not for_review


if __name__=='__main__':
    generate()
