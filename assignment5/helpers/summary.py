"""Structured exports for the assignment. The only Markdown output is results/tables.md."""
import csv
import hashlib
import os
import platform
import sys
from importlib.metadata import version

import numpy as np

from data import CLASSES, DEFAULT_DATA, ROOT, check_data, load_arrays
from helpers.artifacts import BASELINE, RESULTS, read, update_result, write_result
from helpers.evaluation import REFERENCE_TOLERANCE, metrics, reference_deltas, within_tolerance

MODELS = ('mlp', 'cnn', 'vit')
KEYS = ('acc', 'bacc', 'macro_f1', 'auc_ovr', 'auc_mel', 'ece')
LABELS = ('MLP', 'CNN', 'ViT')


def write_csv(name, rows):
    path = RESULTS / name
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export_main(records, calibration, curves):
    path = RESULTS / 'main_metrics.json'
    previous = read(path) if path.exists() else {}
    for name, row in records.items():
        old = previous.get('runs', {}).get(name, {})
        check = old.get('verification')
        if not calibration and check and old['checkpoint_sha256'] == row['checkpoint_sha256']:
            if check['csv_md5'] == hashlib.md5((ROOT/'preds'/f'{name}.csv').read_bytes()).hexdigest():
                row['verification'] = check
    arrays = load_arrays(DEFAULT_DATA)
    counts = {s: np.bincount(arrays[s+'_y'], minlength=7).tolist() for s in ('train','val','test')}
    probs = np.zeros((len(arrays['test_y']), 7))
    probs[:, np.argmax(counts['train'])] = 1
    write_result('main_metrics', dict(classes=CLASSES, counts=counts, runs=records,
                                     majority=metrics(probs, arrays['test_y'])))
    if not calibration:
        return
    from helpers.verify import data_order_probe
    import torch
    compact = {}
    for name, row in calibration.items():
        compact[name] = row.copy()
        for key in ('raw_selective', 'scaled_selective'):
            compact[name][key] = {k:v for k,v in row[key].items() if k not in ('coverage','risk')}
    write_result('calibration', compact)
    write_csv('training_curves.csv', curves)
    packages = ('torch','torchvision','numpy','scikit-learn','Pillow','matplotlib','scipy','psutil')
    write_result('environment', dict(python=sys.version, platform=platform.platform(),
                 logical_cpus=os.cpu_count(), processor=platform.processor(),
                 torch_threads=torch.get_num_threads(), packages={p:version(p) for p in packages}))
    margins = []
    for name in records:
        values = [r for r in curves if r['run'] == name]
        first, second = sorted(values, key=lambda r: float(r['val_macro_f1']), reverse=True)[:2]
        margins.append(dict(run=name, best_epoch=int(first['epoch']), second_epoch=int(second['epoch']),
                            validation_peak_margin=float(first['val_macro_f1'])-float(second['val_macro_f1'])))
    update_result('diagnostics', data_integrity=check_data(), data_order_probe=data_order_probe(),
                  validation_peak_margins=margins)


def compare_seeds(records, baseline, environment):
    """Compare a single environment against the course scores, using all nine runs."""
    runs, means = {}, {}
    expected = {f'{model}_s{seed}' for model in MODELS for seed in range(3)}
    if set(records) != expected:
        raise ValueError(f'Unexpected or missing runs: {set(records) ^ expected}')
    for model in MODELS:
        group_rows = []
        for seed in range(3):
            key = f'{model}_s{seed}'
            row = records[key]
            actual = {k: row[k] for k in REFERENCE_TOLERANCE}
            target = baseline[model]['seeds'][str(seed)]
            delta = reference_deltas(dict(model=model, seed=seed, **actual), baseline)
            runs[key] = dict(**actual, reference={k: target[k] for k in actual},
                             delta=delta, passed=within_tolerance(delta))
            for field in ('best_epoch', 'checkpoint_sha256', 'recorded_threads'):
                if field in row:
                    runs[key][field] = row[field]
            group_rows.append(runs[key])
        means[model] = {k: float(np.mean([v[k] for v in group_rows])) for k in REFERENCE_TOLERANCE}
        for field in ('reference', 'delta'):
            means[model][field] = {
                k: float(np.mean([v[field][k] for v in group_rows])) for k in REFERENCE_TOLERANCE}
        means[model]['passed'] = sum(v['passed'] for v in group_rows)
    failed = [key for key, row in runs.items() if not row['passed']]
    gap = means['cnn']['macro_f1'] - means['vit']['macro_f1']
    return dict(environment=environment, cnn_minus_vit_macro_f1=gap,
                total=len(runs), passed=len(runs)-len(failed),
                failed_runs=failed, runs=runs, means=means)


def reproduction(runs, baseline, gpu, environment):
    for model in MODELS:
        rows = [runs[f'{model}_s{s}']['metrics'] for s in range(3)]
        cm = np.asarray([r['confusion'] for r in rows])
        correct = cm.diagonal(axis1=1, axis2=2)
        f1 = 2 * correct / (cm.sum(1) + cm.sum(2))
        recall = correct / cm.sum(2)
        np.testing.assert_allclose(f1.mean(1), [r['macro_f1'] for r in rows], atol=1e-12, rtol=0)
        np.testing.assert_allclose(recall, [r['per_class_recall'] for r in rows], atol=1e-12, rtol=0)
        np.testing.assert_allclose(recall.mean(1), [r['bacc'] for r in rows], atol=1e-12, rtol=0)
    # Keep the independent GPU reproduction separate from all downstream results.
    primary = {k: dict(row['metrics'], checkpoint_sha256=row['checkpoint_sha256'])
               for k, row in runs.items()}
    windows = (environment['platform'].startswith('Windows') and
               all(row['device'] == 'cpu' for row in primary.values()))
    main_key = 'windows_cpu_main' if windows else 'main_experiment'
    return {
        'erratum': '2026-12-27', 'tolerance': REFERENCE_TOLERANCE,
        'gpu_amp_reproduction': compare_seeds(gpu['runs'], baseline, gpu['environment']),
        main_key: compare_seeds(primary, baseline, environment),
    }


def group(rows):
    return [[rows[f'{model}_s{s}'] for s in range(3)] for model in MODELS]


def export_summary():
    main = read(RESULTS/'main_metrics.json')
    runs = main['runs']
    scores = {name:r['metrics'] for name,r in runs.items()}
    baseline = read(BASELINE)
    archive = RESULTS / 'reproduction_check.json'
    previous = read(archive) if archive.exists() else None
    gpu = (previous['gpu_amp_reproduction'] if previous is not None
           else read(RESULTS / 'diagnostics.json')['gpu_amp_metrics'])
    comparison = reproduction(runs, baseline, gpu, read(RESULTS/'environment.json'))
    rows = [dict(model=r['model'], seed=r['seed'], **{k:r[k] for k in KEYS}) for r in scores.values()]
    for model, values in zip(MODELS, group(scores)):
        for fn in (np.mean, np.std):
            rows.append(dict(model=model, seed=fn.__name__, **{k:fn([r[k] for r in values]) for k in KEYS}))
    rows.append(dict(model='majority_nv',seed='', **{k:main['majority'][k] for k in KEYS}))
    write_csv('main_results.csv', rows)
    with (RESULTS/'training_curves.csv').open(encoding='utf-8', newline='') as stream:
        curves = list(csv.DictReader(stream))
    ablations = read(RESULTS/'ablations.json')
    extensions = read(RESULTS/'extensions.json')
    calibration = read(RESULTS/'calibration.json')
    for name, row in runs.items():
        if row['checkpoint_sha256'] != extensions['screening']['runs'][name]['checkpoint_sha256']:
            raise ValueError(f'Run all to refresh the screening results for {name}')
    tables = build_tables(main, comparison, curves, calibration, ablations, extensions)
    if previous != comparison:
        write_result('reproduction_check', comparison)
    (RESULTS/'tables.md').write_text(tables, encoding='utf-8')


def mean_std(values):
    return f'{np.mean(values):.4f} ± {np.std(values):.4f}'


def interval(row, digits=4):
    lo, hi = row['ci95']
    return f'[{lo:+.{digits}f}, {hi:+.{digits}f}]'


def build_tables(main, comparison, curves, calibration, ablations, extensions):
    """Report tables and four discussion tables, computed without reading prose."""
    tables = []

    def add(title, headers, rows):
        def line(row):
            return '| ' + ' | '.join(map(str, row)) + ' |'
        tables.append('\n'.join([f'## {title}', '', line(headers), line(['---']*len(headers)),
                                 *(line(row) for row in rows)]))

    names = ['光化性角化病及表皮内癌', '基底细胞癌', '良性角化病', '皮肤纤维瘤',
             '黑色素瘤', '黑色素细胞痣', '血管性病变']
    add('类别分布', ['索引','缩写','类别','训练','验证','测试'],
        [[i,c,names[i],*(main['counts'][s][i] for s in ('train','val','test'))]
         for i,c in enumerate(CLASSES)])
    runs = main['runs']
    scores = {k:r['metrics'] for k,r in runs.items()}
    def values(row):
        return f"{row['macro_f1']:.4f} / {row['acc']:.4f}"

    def differences(row):
        delta = row['delta']
        return f"{delta['macro_f1']:+.4f} / {delta['acc']:+.4f}"

    def verdict(row):
        return '通过' if row['passed'] else '超差'

    limits = comparison['tolerance']
    gpu = comparison['gpu_amp_reproduction']
    main_key = 'windows_cpu_main' if 'windows_cpu_main' in comparison else 'main_experiment'
    primary = comparison[main_key]
    main_label = 'Windows CPU 主实验' if main_key == 'windows_cpu_main' else '主实验'
    tables.append(f"## 复现核对（{comparison['erratum']} 课程勘误）\n\n"
                  f"每个种子须同时满足 `|Δmacro-F1| ≤ {limits['macro_f1']:.3f}` 和 "
                  f"`|Δacc| ≤ {limits['acc']:.3f}`。按未舍入值判定，差值为实测减参考。"
                  "下表按环境分别计算三种子平均 macro-F1。")
    add('两组实验的复现结果', ['环境', '通过组数', '超差项', *LABELS, 'CNN − ViT'],
        [[name, f"{r['passed']}/{r['total']}", '、'.join(r['failed_runs']) or '无',
          *(f"{r['means'][m]['macro_f1']:.4f}" for m in MODELS),
          f"{r['cnn_minus_vit_macro_f1']:+.4f}"]
         for name, r in ((main_label, primary), ('GPU + AMP 复核', gpu))])
    seed_rows = []
    for model, label in zip(MODELS, LABELS):
        for seed in range(3):
            row = primary['runs'][f'{model}_s{seed}']
            seed_rows.append([label, seed, row['best_epoch'], values(row), values(row['reference']),
                              differences(row), verdict(row)])
    add(main_label + '逐种子核对', ['模型','种子','最佳轮','实测 F1 / Acc','参考 F1 / Acc',
                                  'ΔF1 / ΔAcc','判定'], seed_rows)
    for model, label in zip(MODELS, LABELS):
        rows = []
        for seed in range(3):
            row = gpu['runs'][f'{model}_s{seed}']
            rows.append([seed, row['best_epoch'], values(row), values(row['reference']),
                         differences(row), verdict(row)])
        mean = gpu['means'][model]
        rows.append(['三种子均值', '—', values(mean), values(mean['reference']),
                     differences(mean), f"{mean['passed']}/3 通过"])
        add('GPU + AMP · '+label, ['种子','最佳轮','实测 F1 / Acc','参考 F1 / Acc',
                                   'ΔF1 / ΔAcc','判定'], rows)
    grouped = list(zip(LABELS, group(scores)))
    add(main_label, ['模型','Accuracy','Balanced acc','Macro-F1','AUC OvR','AUC mel','ECE'],
        [[label,*(mean_std([r[k] for r in rows]) for k in KEYS)] for label,rows in grouped] +
        [['全部预测 nv',*(f"{main['majority'][k]:.4f}" for k in KEYS)]])
    add('逐类召回', ['模型',*CLASSES],
        [[label,*(mean_std([r['per_class_recall'][i] for r in rows]) for i in range(7))]
         for label,rows in grouped])
    if 'custom_res_cnn' in extensions and all(r['device'] == 'cpu' for r in scores.values()):
        residual = extensions['custom_res_cnn']['runs']
        pairs = [('SmallCNN', [scores[f'cnn_s{s}'] for s in range(3)]),
                 ('ResSmallCNN', [residual[f'res_cnn_s{s}']['metrics'] for s in range(3)])]
        add('卷积结构对照', ['模型','参数量','Accuracy','Balanced acc','Macro-F1','AUC OvR',
                            'AUC mel','ECE','mel 召回'],
            [[label, f"{rows[0]['params']:,}", *(mean_std([r[k] for r in rows]) for k in KEYS),
              mean_std([r['per_class_recall'][CLASSES.index('mel')] for r in rows])]
             for label, rows in pairs])
    f1 = ablations['f1_contrasts']
    labels = dict(zip(MODELS,LABELS))
    def pair(key):
        return ' − '.join(labels[m] for m in key.split('-'))
    add('配对比较', ['模型差值','三种子平均 macro-F1 之差','图像级 95% 区间'],
        [[pair(k),f"{v['delta']:+.4f}",interval(v)] for k,v in f1['mean_over_seeds'].items()])

    runtime, throughput, ece, cutoffs, binary, screening, misses, confidence = ([] for _ in range(8))
    for model,label,rows,cal in zip(MODELS,LABELS,group(runs),group(calibration)):
        per_epoch = []
        for seed in range(3):
            trace = [r for r in curves if r['run']==f'{model}_s{seed}']
            per_epoch.append(float(trace[-1]['seconds'])/len(trace))
        runtime.append([label, f"{rows[0]['metrics']['params']:,}", mean_std(per_epoch),
                        mean_std([r['metrics']['seconds'] for r in rows]),
                        mean_std([r['memory']['peak_rss_bytes']/2**20 for r in rows])])
        devices = sorted({r['inference']['device'] for r in rows})
        throughput.append([label,mean_std([r['inference']['images_per_second'] for r in rows]),
                           f"{','.join(devices)}，batch=256，含图像预处理"])
        def stats(group_key, field):
            values = [r[group_key][field] for r in cal]
            return mean_std(values) if None not in values else '无可用阈值'
        ece.append([label, mean_std([r['temperature'] for r in cal]), stats('raw','ece'),
                    stats('scaled','ece'), stats('raw_selective','coverage_below_10pct'),
                    stats('raw_selective','risk_at_80pct')])
        success = sum(r['validation_cutoff']['risk'] is not None and r['validation_cutoff']['risk']<.1 for r in cal)
        cutoffs.append([label,*(stats('validation_cutoff',k) for k in ('threshold','coverage','risk')),f'{success}/3'])
        binary.append([label,*(stats(k,v) for k in ('melanoma_raw','melanoma_scaled')
                               for v in ('sensitivity','specificity'))])
        for method,source in [('fixed','0.5'),('test','验证集选择')]:
            pts = [extensions['screening']['runs'][f'{model}_s{s}'][method] for s in range(3)]
            screening.append([label,source,*(mean_std([p[k] for p in pts]) for k in ('sensitivity','specificity')),
                              *(f'{np.mean([p[k] for p in pts]):.1f}' for k in ('false_negatives','false_positives','flagged'))])
        cm = np.mean([r['metrics']['confusion'] for r in rows],axis=0)
        mistakes = sorted([(c,cm[4,i]) for i,c in enumerate(CLASSES) if i!=4],key=lambda p:-p[1])
        misses.append([label,f'{cm[4].sum()-cm[4,4]:.1f}','、'.join(f'{c} {n:.1f}' for c,n in mistakes[:2]),
                       f"{np.mean([r['raw_selective']['risk_at_80pct'] for r in cal]):.2%}",
                       *(f"{np.mean([r['melanoma_selective80'][k] for r in cal]):.1f}" for k in
                         ('referred_melanoma','accepted_melanoma_false_negatives','accepted_melanoma_false_positives'))])
        raw,scaled = [np.mean([r[k]['ece'] for r in cal]) for k in ('raw','scaled')]
        confidence.append([label,*(f'{x:.4f}' for x in (np.mean([r['mean_confidence'] for r in cal]),
                           np.mean([r['metrics']['acc'] for r in rows]),raw,scaled,scaled-raw))])
    add('资源使用', ['模型','参数量','每 epoch 秒','总秒数','采样峰值内存 MiB'], runtime)
    add('独立推理', ['模型','图像/秒','口径'], throughput)
    add('置信度校准', ['模型','T','原 ECE','缩放 ECE','错误率<10%的最大覆盖率','80%覆盖率错误率'], ece)
    add('验证阈值迁移', ['模型','验证集所选阈值','测试覆盖率','测试错误率','错误率低于 10% 的种子数'], cutoffs)
    add('黑色素瘤二分类', ['模型','原敏感度','原特异度','缩放敏感度','缩放特异度'], binary)
    add('筛查阈值', ['模型','阈值','敏感度','特异度','漏检','误报','阳性总数'], screening)
    ab = {k:v['metrics'] for k,v in ablations['runs'].items()}
    add('消融实验', ['实验','Accuracy','Macro-F1','参数量','总秒数'],
        [[k,f"{r['acc']:.4f}",f"{r['macro_f1']:.4f}",r['params'],f"{r['seconds']:.1f}"] for k,r in ab.items()])
    weighted = extensions['weighted_cnn_s0']['metrics']
    add('加权对照', ['CNN','最佳轮','准确率','Macro-F1','df 召回','mel 召回','nv 召回','mel AUC','ECE'],
        [[name, r['best_epoch'], f"{r['acc']:.4f}", f"{r['macro_f1']:.4f}",
          *(f"{r['per_class_recall'][i]:.4f}" for i in (3,4,5)), f"{r['auc_mel']:.4f}", f"{r['ece']:.4f}"]
         for name, r in [('原始交叉熵', scores['cnn_s0']), ('逆频率加权', weighted)]])
    fractions = []
    for n in (10,25,50,100):
        points = [scores[m+'_s0'] if n==100 else ab[f'data_{m}_{n}'] for m in MODELS]
        fractions.append([f'{n}%',*(f"{r['macro_f1']:.4f}" for r in points)])
    add('数据量曲线', ['训练比例',*LABELS], fractions)
    crossings = []
    for k,levels in [('vit-mlp',(10,25)),('vit-cnn',(50,100))]:
        for n in levels:
            r = f1['seed0_by_fraction'][k][str(n)]
            crossings.append([pair(k),f'{n}%',f"{r['delta']:+.4f}",interval(r,5)])
    add('交叉区间', ['差值','训练比例','macro-F1 差','95% 区间'], crossings)
    add('转交与漏检', ['模型','全量漏检','主要去向','保留集错误率','转交 mel','保留集漏检','保留集误报 mel'], misses)
    add('校准变化', ['模型','平均置信度','准确率','原 ECE','缩放后 ECE','ECE 变化'], confidence)
    return '\n\n'.join(tables) + '\n'
