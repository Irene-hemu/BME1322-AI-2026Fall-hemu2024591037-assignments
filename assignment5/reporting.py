"""Generate tables, figures and the report from measured artifacts."""
import json
import importlib.metadata
import platform
import sys
import os
import hashlib
from pathlib import Path

import numpy as np
import torch

from ablations import experiments,ablation_run,evaluate_masks
from artifacts import export_run,main_run
from calibration import run as calibrate
from data import CLASSES, DEFAULT_DATA, RUNS, load_arrays
from explain import run as explain, paired
from infer import run as infer
from plotting import (ROOT, exploration, training_and_confusion,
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


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def meanstd(values):
    values=np.asarray(values)
    return f'{values.mean():.4f} ± {values.std(ddof=0):.4f}'


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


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
    records,calibration,verification={},{},{}
    for model in ('mlp','cnn','vit'):
        records[model],calibration[model],verification[model]=[],[],[]
        for seed in (0,1,2):
            run_dir=main_run(model,seed)
            saved=result_root/'02_main'/f'{model}_s{seed}'
            export_run(run_dir,saved)
            records[model].append(read(saved/'metrics.json'))
            inference=infer(run_dir/'best.pt')
            (saved/'inference_metrics.json').write_text(json.dumps(inference,indent=2))
            verification[model].append(check(run_dir/'best.pt',saved/'verification'))
            calibration[model].append(calibrate(run_dir/'best.pt',saved/'calibration.json'))
    exploration()
    training_and_confusion(records)
    calibration_figures(calibration)
    (result_root/'main_summary.json').write_text(json.dumps(dict(main=records,calibration=calibration,
                                                               verification=verification),indent=2))
    margins=[]
    for model in ('mlp','cnn','vit'):
        for seed in range(3):
            name=f'{model}_s{seed}'
            history=read(result_root/'02_main'/name/'training_history.json')
            ranked=sorted(history,key=lambda r:float(r['val_macro_f1']),reverse=True)
            margins.append(dict(run=name,best_epoch=int(ranked[0]['epoch']),second_epoch=int(ranked[1]['epoch']),
                                validation_peak_margin=float(ranked[0]['val_macro_f1'])-float(ranked[1]['val_macro_f1'])))
    (result_root/'01_pipeline').mkdir(exist_ok=True)
    (result_root/'01_pipeline'/'validation_peak_margins.json').write_text(json.dumps(margins,indent=2))
    (result_root/'01_pipeline'/'recovery_check.json').write_text(json.dumps(recovery_check(main_run('mlp',0)),indent=2))
    return records,calibration,verification


def generate():
    records,calibration,verification=evaluate_main()
    result_root=ROOT/'results'
    ablation={}
    for entry in experiments():
        name=entry['name']
        run_dir=ablation_run(entry)
        saved=result_root/'03_ablations'/name
        export_run(run_dir,saved)
        ablation[name]=read(saved/'metrics.json')
    data_curve(records,ablation)
    evaluate_masks()
    attribution=ROOT/'figures'/'08_attribution'
    manifests={}
    for model in ('cnn','vit'):
        manifests[model]=explain(main_run(model,0)/'best.pt',attribution)
    paired(main_run('cnn',0)/'best.pt',main_run('vit',0)/'best.pt',attribution)
    no_position_entry=next(e for e in experiments() if e['name']=='no_position_vit')
    explain(ablation_run(no_position_entry)/'best.pt',ROOT/'figures'/'09_no_position')
    from position_check import check as check_position
    check_position(main_run('vit',0)/'best.pt',
                   ablation_run(no_position_entry)/'best.pt',
                   result_root/'03_ablations'/'position_equivariance.json')
    summary=dict(main=records,calibration=calibration,ablations=ablation,verification=verification)
    (result_root/'summary.json').write_text(json.dumps(summary,indent=2))
    write_report(records,calibration,ablation,manifests)
    from discussion import write
    write(ROOT,records,calibration,ablation)


def write_report(records,calibration,ablation,manifests):
    reference=read(ROOT/'references/baseline_scores.json')
    environment=read(ROOT/'results/environment.json')
    packages=environment['packages']
    integrity=read(ROOT/'results/01_pipeline/data_integrity.json')
    arrays=load_arrays(DEFAULT_DATA)
    means={model:{key:np.mean([r[key] for r in rows]) for key in KEYS} for model,rows in records.items()}
    majority_probs=np.zeros((len(arrays['test_y']),7)); majority_probs[:,5]=1.
    from evaluation import metrics
    majority=metrics(majority_probs,arrays['test_y'])
    class_names=['光化性角化病及表皮内癌','基底细胞癌','良性角化病','皮肤纤维瘤',
                 '黑色素瘤','黑色素细胞痣','血管性病变']
    class_table=table(['索引','缩写','类别','训练','验证','测试'],
                      [[i,CLASSES[i],class_names[i]]+[int((arrays[f'{split}_y']==i).sum())
                                                     for split in ('train','val','test')] for i in range(7)])
    main_table=table(['模型','Accuracy','Balanced acc','Macro-F1','AUC OvR','AUC mel','ECE'],
                     [[model.upper()]+[meanstd([r[k] for r in rows]) for k in KEYS] for model,rows in records.items()]+
                     [['全部预测 nv']+[f'{majority[k]:.4f}' for k in KEYS]])
    recall_table=table(['模型']+CLASSES,[[model.upper()]+[meanstd([r['per_class_recall'][c] for r in rows]) for c in range(7)] for model,rows in records.items()])
    reproduction=[]
    failures=[]
    for model in ('mlp','cnn','vit'):
        rows=[]
        for seed,result in enumerate(records[model]):
            target=reference[model]['seeds'][str(seed)]
            df1=result['macro_f1']-target['macro_f1']; dacc=result['acc']-target['acc']
            passed=abs(df1)<=.015 and abs(dacc)<=.015
            if not passed:
                failures.append(f'{model}_s{seed}')
            rows.append([seed,f"{result['macro_f1']:.4f} / {result['acc']:.4f}",
                         f"{target['macro_f1']:.4f} / {target['acc']:.4f}",f'{df1:+.4f} / {dacc:+.4f}',
                         '通过' if passed else '超差'])
        reproduction.append(f'### {model.upper()}\n\n'+table(['种子','实测 F1 / acc','发布参考 F1 / acc','差值 F1 / acc','±0.015'],rows))
    runtime_rows=[]
    for model,rows in records.items():
        epoch_seconds=[]
        for seed in (0,1,2):
            history=read(ROOT/'results'/'02_main'/f'{model}_s{seed}'/'training_history.json')
            epoch_seconds.append(float(history[-1]['seconds'])/len(history))
        memory_values=[read(ROOT/'results'/'02_main'/f'{model}_s{s}'/'memory.json')['peak_rss_bytes']/2**20 for s in range(3)]
        runtime_rows.append([model.upper(),f"{rows[0]['params']:,}",meanstd(epoch_seconds),
                             meanstd([r['seconds'] for r in rows]),
                             meanstd(memory_values)])
    calibration_rows=[]
    for model,rows in calibration.items():
        calibration_rows.append([model.upper(),meanstd([r['temperature'] for r in rows]),
                                 meanstd([r['raw']['ece'] for r in rows]),meanstd([r['scaled']['ece'] for r in rows]),
                                 meanstd([r['raw_selective']['coverage_below_10pct'] for r in rows]),
                                 meanstd([r['raw_selective']['risk_at_80pct'] for r in rows])])
    clinical_rows=[]
    for model,rows in calibration.items():
        clinical_rows.append([model.upper(),meanstd([r['melanoma_raw']['sensitivity'] for r in rows]),
                              meanstd([r['melanoma_raw']['specificity'] for r in rows]),
                              meanstd([r['melanoma_scaled']['sensitivity'] for r in rows]),
                              meanstd([r['melanoma_scaled']['specificity'] for r in rows])])
    throughput=[]
    for model in records:
        values=[read(ROOT/'results'/'02_main'/f'{model}_s{s}'/'inference_metrics.json')['images_per_second'] for s in range(3)]
        throughput.append([model.upper(),meanstd(values),'cpu; batch=256; 含图像预处理'])
    baseline_note=[]
    for model in records:
        path=ROOT/'results'/'01_pipeline'/f'reference_{model}_s0_cuda.json'
        if path.exists():
            direct=read(path)
            own=read(ROOT/'runs'/f'{model}_s0'/'attempt_01'/'metrics.json')
            baseline_note.append(f"环境诊断（torch2.11/GPU，不参与主表）：教师{model.upper()} seed0 F1={direct['macro_f1']:.6f}，本实现同环境F1={own['macro_f1']:.6f}。")
    cpu_reference=read(ROOT/'results'/'01_pipeline'/'reference_mlp_s0_cpu.json')
    baseline_note.append(f"固定参考依赖后（torch2.9.1/CPU），教师MLP seed0 F1={cpu_reference['macro_f1']:.6f}，本实现F1={records['mlp'][0]['macro_f1']:.6f}，差值={records['mlp'][0]['macro_f1']-cpu_reference['macro_f1']:+.6f}。")
    original_check=ROOT/'results'/'01_pipeline'/'reference_unmodified_comparison.json'
    if original_check.exists():
        check=read(original_check)
        baseline_note.append(f"零改动对照直接运行课程原始baselines.py及其非持久DataLoader（MLP seed2、CPU、8线程）：测试F1={check['original_macro_f1']:.6f}、accuracy={check['original_acc']:.6f}；与本实现的混淆矩阵一致={check['confusion_equal']}，40轮打印验证F1均一致={check['all_printed_validation_f1_equal']}。原脚本也超出发布F1参考的±0.015容差，差值={check['published_f1_delta']:+.6f}。命令、源文件哈希和逐轮核对保存在results/01_pipeline/reference_unmodified_comparison.json及同目录原始输出。此对照将差异定位到本机执行环境与发布参考之间；具体来源仍需教师原始环境或逐轮日志核实。")
    ablation_rows=[]
    for name,result in ablation.items():
        ablation_rows.append([name,f"{result['acc']:.4f}",f"{result['macro_f1']:.4f}",result['params'],f"{result['seconds']:.1f}"])
    figures=[]
    for model in ('cnn','vit'):
        figures.append(f'### {model.upper()}：六个案例\n')
        for record in manifests[model]:
            figures.append(f"![{model} test {record['index']}](figures/08_attribution/{record['figure']})\n\n"
                           f"测试下标 {record['index']}；情形 `{record['group']}`；真实 {CLASSES[record['true']]}，预测 {CLASSES[record['pred']]}，置信度 {record['confidence']:.4f}。"
                           f"7×7原始非负图的最大—最小差为{record['grid_span']:.3g}。"
                           '逐图min-max，叠加透明度0.4；颜色表达图内相对强度。\n')
    zero=read(ROOT/'figures'/'08_attribution'/'cnn_zero_input_check.json')
    position_test=read(ROOT/'results/03_ablations/position_equivariance.json')
    mask_contrasts=read(ROOT/'results/03_ablations/mask_contrasts.json')
    text=f'''# Assignment 5：皮肤镜七分类与归因

## 总体设计与复现

数据采用课程提供的 DermaMNIST 固定划分（7007/1003/2005），输入为 28×28 RGB，7 类，数据许可为CC BY-NC 4.0。仅使用训练集统计量 mean=(0.7631,0.5381,0.5614)、std=(0.1366,0.1543,0.1692)。训练、验证、测试保持分离，验证集负责选 epoch 和拟合温度，测试集只用于最终评价。

数据文件为{integrity['bytes']:,}字节，MD5为{integrity['md5']}，与[MedMNIST官方数据描述](https://raw.githubusercontent.com/MedMNIST/MedMNIST/main/medmnist/info.py){'一致' if integrity['matches_official_md5'] else '不一致，需核查输入文件'}。核验记录见results/01_pipeline/data_integrity.json。

在仓库根执行：

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r assignment5/requirements.txt
python assignment5/main.py --stage all
python assignment5/main.py --stage infer
```

数据可放在assignment5/assignment5-data或仓库根assignment5-data目录，也支持原始解压包中的路径；环境变量ASSIGNMENT5_DATA可指定绝对路径，train.py另提供--data选项。数据和权重由本机保留，不提交到Git。建议使用独立虚拟环境，完整步骤见README.md。`--stage all` 包含主实验、13次额外训练、推理、校准、归因和报告生成；完整且可加载的运行会复用。代码模块承担单一职责，实验配置和历史导出至results，规范来源保存在harness/CONTEXT.md。

MLP：2352→256→256→7，前两层使用 BN1d 和 ReLU；加宽对照 hidden=512。CNN：stem 3→48，stage1 48→48 后池化，stage2 48→96→96 后池化，stage3 96→192→192，卷积均为 3×3+BN2d+ReLU，末层为 7×7，GAP 后接分类器。ViT：patch=4、49 patch+1 CLS、维度128、4层4头、MLP ratio=2、可学习位置编码、CLS→LayerNorm→Linear。结构定义沿用课程发布的baselines.py并标明来源，训练管线、独立推理和归因另行实现；主实验不使用预训练权重。

所有模型均使用 AdamW（lr=1e-3、weight_decay=0.05）、batch=128、40 epoch、3 epoch warmup+逐 step cosine、label smoothing=0.1。增强顺序为 RandomResizedCrop(28,scale=(0.7,1.0))、水平翻转、垂直翻转、ColorJitter(0.1,0.1,0.1,0.02)、ToTensor、Normalize。验证/测试无随机增强。保存验证 macro-F1 最高的 epoch。学习率未对任一模型单独搜索。

三个模型采用相同的数据增强分布。参考实现先初始化模型再迭代DataLoader，模型初始化消耗的随机数不同，因此同种子下三模型的数据顺序并非逐步配对；采样核验见results/01_pipeline/data_order_probe.json。此处保持参考实现的随机数消耗顺序，模型间比较采用三个种子的均值与波动。

随机性固定 Python、NumPy 和 PyTorch 的 seed=0/1/2；cuDNN deterministic=True、benchmark=False。正式主实验及消融均在同一隔离环境使用CPU，AMP关闭；GPU仅用于早期环境诊断。独立推理固定TF32选项，以满足不同 batch size 的概率误差要求。Windows 使用4个持久 worker，并在每轮按原 DataLoader 的 base_seed 重置各 worker；三个 epoch 的全部增强张量、标签和主进程 RNG 状态逐位相同，证据见 results/01_pipeline/loader_equivalence.json。确定性验证/测试使用 num_workers=0，不改变 iterator 的主进程 seed 消耗。

## 数据探索

{class_table}

![类别分布](figures/01_data_distribution.png)

![每类三张训练样图](figures/02_class_examples.png)

nv 占训练集 {np.mean(arrays['train_y']==5):.1%}，df 仅 {np.mean(arrays['train_y']==3):.1%}，因此 accuracy 必须结合 balanced accuracy、macro-F1 和逐类召回解释。28×28 能保留大致色彩及形状，细小色素网、边界和采集伪影混合在同一像素中；归因网格更低，仅7×7，一格覆盖4×4像素，双线性放大只改善显示。

## 复现核对

{'\n\n'.join(reproduction)}

{'发布参考全部在容差内。' if not failures else '发布参考超差行：'+', '.join(failures)+'。这些行保持超差标记，不通过调整学习率、挑种子或使用测试集选 epoch 迎合参考值。'}

{' '.join(baseline_note)}

正式环境使用PyTorch {packages['torch']}、torchvision {packages['torchvision']}、NumPy {packages['numpy']}、scikit-learn {packages['scikit-learn']}、Pillow {packages['Pillow']}；Python {environment['python'].split()[0]}，系统 {environment['platform']}。CPU标识为{environment['processor']}，系统有{environment['logical_cpus']}个逻辑处理器，训练固定8个PyTorch计算线程。早期诊断使用torch2.11/GPU。直接执行教师训练和模型函数的结果另存results/01_pipeline；这一对照用于区分实现错误和跨环境数值差异。发布JSON的per_class_recall存在口径错误：参考代码调用f1_score，本报告使用recall_score，逐类召回不与错误字段做容差核对。

## 主实验

以下均为3个种子的均值±总体标准差（ddof=0），与参考 JSON 的统计口径一致。

{main_table}

多数类硬概率基线的 AUC=0.5，ECE较高，因为它以置信度1输出 nv。它的 accuracy 已达0.669，说明只看整体正确率会掩盖少数类的失误。

{recall_table}

CNN 相对 MLP 的 macro-F1 均值变化为 {means['cnn']['macro_f1']-means['mlp']['macro_f1']:+.4f}；ViT 相对 CNN 为 {means['vit']['macro_f1']-means['cnn']['macro_f1']:+.4f}。对差异的解释还需结合种子标准差和加宽 MLP 对照，详见 analysis.md。

![验证集训练曲线](figures/03_training_curves.png)

![混淆矩阵](figures/04_confusion_matrices.png)

混淆矩阵逐行归一化，显示三种子均值；每行的分母为该类测试样本数。所有模型的2005条逐样本概率保存于 preds，逐种子指标和40轮历史保存于 results/02_main。

### 参数、时间与内存

{table(['模型','参数量','每 epoch 秒','总秒数','采样峰值内存 MiB'],runtime_rows)}

时间采用 perf_counter，包含数据管线和验证；每 epoch 为40轮总训练时间除以40，包含首轮 worker 启动。部分早期运行与环境诊断并行，实际耗时受当时负载影响，不用它单独断言结构的计算效率。内存为每0.5秒采样的训练进程及数据worker RSS之和的最大值，采样数和范围保存在各run的memory.json；共享页会在进程间重复计数。完整config及实际耗时均保留；CPU预算按每次运行≤900秒核对。

## 独立推理、校准与弃权

检查点含 state_dict、完整结构参数、类别顺序、训练归一化常量、种子、best epoch、验证 macro-F1、数据 SHA256、实际配置和源码哈希。infer.py 只导入模型、数据和评价模块，不读取训练脚本全局变量；固定 eval()+no_grad()。构造器默认值从实际训练模块展开入检查点，权重保持不变。

{table(['模型','图像/秒','口径'],throughput)}

每个模型每个种子均核对 batch=256 与31的概率最大差<1e-6，重复CSV的MD5完全一致，证据见各 results/02_main/*/verification/verification.json。CSV按split下标排序，列名、argmax、confidence和概率和均由 verify.py 核验。

![可靠性图](figures/05_reliability.png)

可靠性图显示 seed 0，15个等宽分箱，只连接非空箱；各箱样本数保存在 calibration.json。温度 T 通过最小化验证集 NLL 拟合，约束 T>0，随后固定 T 在测试集计算 ECE。T不改变单个样本的argmax，因此七分类准确率保持不变；跨样本的置信度排序及固定 mel 阈值的输出可改变。

{table(['模型','T','原 ECE','缩放 ECE','错误率<10%的最大覆盖率','80%覆盖率错误率'],calibration_rows)}

![风险覆盖率曲线](figures/06_risk_coverage.png)

风险曲线按未校准置信度从高到低保留样本，阴影为三个种子的±1标准差。最大覆盖率由经验累计错误率严格<10%的所有前缀中取最大值，属于该测试集上的描述，部署阈值应在独立验证数据上选定。

### 黑色素瘤派生二分类

直接使用七分类输出的 prob_mel，真值为 y==4。以下敏感度和特异度采用预先固定的0.5阈值，分别报告温度缩放前后；auc_mel见主表。

{table(['模型','原敏感度','原特异度','缩放敏感度','缩放特异度'],clinical_rows)}

## 热图归因

Grad-CAM 用 stage3 的 forward hook 取实际分类头输入，用张量 hook 取预测类别 logit 的梯度。先在7×7上计算 ReLU(sum_k mean_ij(d logit/d A_k) A_k)，随后双线性上采样到28×28，再逐图min-max。ViT对每层4头取均值，加入I后除以2，按最后层到第一层的顺序矩阵累乘，取CLS对49个patch的权重。Rollout不使用类别梯度，解释的是信息混合路径。

CNN与ViT各取六个案例：正确样本按置信度取最高和最低各两张，错误样本取置信度最高两张。所有图采用相同归一化、色图和叠加透明度；逐图观察与判断见[归因说明](attribution_notes.md)。

CNN 的 GAP+Linear 提供独立恒等式：ReLU前 CAM = sum_k W_ck A_k /49。全零输入上的恒等式最大误差为 {zero['linear_identity_max_error']:.3g}。对全部七个类别逐一检验，全零标准化输入的CAM空间范围最大为 {zero['max_zero_cam_range']:.6f}，消除BN的running_mean和beta偏置后最大范围为 {zero['max_controlled_range']:.6f}；逐类结果保存在cnn_zero_input_check.json。该干预与独立公式检查用于区分网络边界响应和hook实现错误。单个类别在ReLU后可以恰好全零，因此保留七类结果和ReLU前的范围。

原始RGB全黑图经过归一化后为逐通道常数-mean/std，与标准化张量全零不同。七类CAM的最大空间范围为{zero['max_raw_black_cam_range']:.6f}；保持权重和BN不变，仅将卷积零填充改为复制边界后，最大范围为{zero['max_raw_black_replicated_padding_range']:.3g}。这个独立对照定位了常数输入下的边界效应。

{'\n'.join(figures)}

同图逐格比较见 figures/08_attribution/paired_*.png，共六张，读取与CNN六例相同的测试下标，并同时展示两模型的原始7×7网格。逐图观察和对应比较写在 attribution_notes.md。

两个7×7网格统一的是显示分辨率。按卷积和池化核逐层计算，该CNN末层的理论感受野为32×32，超过输入大小；其特征高度重叠。4像素是相邻网格中心的步长，不能把每格当成只依赖独立4×4区域。ViT rollout追踪初始patch信息流，Grad-CAM则加权末层特征，两者的数值含义也不同。

## 消融

{table(['实验','Accuracy','Macro-F1','参数量','总秒数'],ablation_rows)}

![训练数据量曲线](figures/07_data_curve.png)

数据量使用seed0的固定随机排列前缀，10%、25%、50%训练集彼此嵌套，100%直接复用主实验seed0；三模型使用同一组下标。每次仍训练40轮，图中为单种子结果，无重复种子的置信区间。去位置编码实验从初始化开始置零并冻结pos_embed，其他设置相同，rollout图见 figures/09_no_position。

另对验证集前32张输入固定重排49个patch，检查无位置模型的置换性质：logit最大变化为{position_test['no_position_logit_max_abs_diff']:.3g}，rollout逆置换后的最大变化为{position_test['no_position_rollout_unpermuted_max_abs_diff']:.3g}；记录保存在results/03_ablations/position_equivariance.json，解释见analysis.md。

掩码在训练随机增强后应用，并在验证/测试保持相同固定区域：仅边框保留四周4像素，仅中心保留20×20区域，其余像素设为原始RGB零值（归一化后为-mean/std）。这一顺序避免裁剪把被遮挡区域移动到可见区。掩码模型从零重新训练，区别于对完整模型做测试期遮挡；背景信息和病灶超出中心区域均可能影响该对照，结合图像解读见 analysis.md。

边框保留384/784≈49%的像素，中心保留400/784≈51%。以图像为独立单位的配对bootstrap（10000次，seed=2026），边框模型相对多数类的accuracy差为{mask_contrasts['mask_border_cnn']['accuracy_difference']:+.4f}，95%区间为[{mask_contrasts['mask_border_cnn']['bootstrap_95pct'][0]:+.4f}, {mask_contrasts['mask_border_cnn']['bootstrap_95pct'][1]:+.4f}]；中心模型相对完整CNN seed0的差为{mask_contrasts['mask_center_cnn']['accuracy_difference']:+.4f}。完整区间及配对计数见results/03_ablations/mask_contrasts.json。边缘仍可能包含病灶像素，这一实验量化外围信息与标签的关联。

## 数据质量、实验日志与讨论

类别不平衡使nv主导accuracy，本报告以macro-F1选模型并单列mel召回。当前npz没有患者身份或病灶ID，无法排除患者级跨划分相关性；固定测试集上的结果可能比独立患者评价乐观。标尺、墨迹与色偏保留在输入中，掩码实验和逐图归因用于检查它们与分类的关联。

完整四题讨论、容量对照和可检验后续实验见 [analysis.md](analysis.md)。实验诊断日志如下：

1. 默认CUDA推理将batch256改成31时概率最大差4.407e-4。假设为TF32和算法选择的数值误差；关闭TF32并固定确定性后，CNN冒烟差降到2.980e-7，正式九个检查点均单独复核。
2. 三轮1031样本的DataLoader追踪中，复用worker前后增强张量、标签及主进程RNG逐位一致，加载测试37.31秒→12.50秒。假设Windows spawn为瓶颈；复用进程并按原base_seed重播，优化后正式40轮总时间见上表。
3. 早期CNN冒烟模型的全零输入CAM范围为0.0182，独立CAM恒等式仍通过；消除BN偏移后范围归零。正式模型进一步检查全部七个类别，结果见归因节和逐类JSON。此发现修正了将空白图的非恒定响应直接归咎于hook的初始判断。
4. 早期训练在Windows反复spawn时修改data.py，旧Dataset对象缺少新增mask属性，worker报AttributeError。该未完成运行不参与统计；后续固定数据模块并使用持久worker，所有有效运行均保存40轮历史及完整检查点。

## AI使用声明与引用

使用OpenAI Codex辅助阅读讲义、组织代码、实现训练和绘图、运行数值核验及起草报告。AI最初未约束GPU推理的TF32设置，导致改变batch size后概率差达4.407e-4；独立核验发现超出1e-6要求，关闭TF32并固定确定性后修正。另一次在Windows worker重启期间修改数据模块，造成旧对象缺少mask属性而失败；该未完成运行被排除，之后冻结数据接口并验证持久worker与原序列相同。检查教师代码时还发现per_class_recall实际计算逐类F1，本实现使用recall_score。所有正式数字来自本机保存的运行记录，视觉判读由本次AI对实际导出图检查后记录，不虚构人工阅片或临床判断。若由学生提交，应阅读代码、核对结论并按课程要求如实保留本声明。

- 课程提供：Dermoscopic Classification and Attention Attribution (Assignment - 5)，2026-11-30；baselines.py、baseline_scores.json及数据README。
- Tschandl et al. (2018), HAM10000, Scientific Data 5,180161. https://doi.org/10.1038/sdata.2018.161
- Yang et al. (2023), MedMNIST v2, Scientific Data 10,41. https://doi.org/10.1038/s41597-022-01721-8
- Abnar & Zuidema (2020), Quantifying Attention Flow in Transformers. https://aclanthology.org/2020.acl-main.385/
- Selvaraju et al. (2017), Grad-CAM. https://arxiv.org/abs/1610.02391
- Guo et al. (2017), On Calibration of Modern Neural Networks. https://proceedings.mlr.press/v70/guo17a.html
- 工程规范：https://github.com/Irene-hemu/agent-standards ，固定commit见harness/CONTEXT.md。AI辅助交流：本仓库对应的Codex作业完成会话。
'''
    (ROOT/'report.md').write_text(text,encoding='utf-8')
    (ROOT/'results'/'reproduction_check.json').write_text(json.dumps(dict(failed_runs=failures,tolerance=.015),indent=2))


if __name__=='__main__':
    generate()
