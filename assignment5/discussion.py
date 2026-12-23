"""Build the four discussions from the saved metrics and attribution controls."""
from pathlib import Path
from artifacts import read

import numpy as np

from data import CLASSES


def write(root,records,calibration,ablation,reviewed=True):
    from reporting import display, table
    extra = ''
    diagnostic = Path(root)/'results/01_pipeline/reference_diagnosis.json'
    if diagnostic.exists():
        evidence = read(diagnostic)
        trial = evidence['validation_ensemble']
        individual = trial['average_individual']
        pooled = trial['mean_probability']
        if all(evidence['checkpoint_comparison'][name]['checkpoint_sha256'] ==
               (Path(root)/'results/02_main'/name/'checkpoint_sha256.txt').read_text().strip()
               for name in trial['members']):
            best = max(row['best_val_macro_f1'] for m in ('cnn','vit') for row in records[m])
            extra = (f"**提高准确率需要付出什么代价？** 在 {trial['count']:,} 张验证图上，把 CNN 和 ViT 各三个种子的七类概率等权平均，再取最大值。"
                     f"与六个单模型的指标均值相比，准确率从 {individual['acc']:.2%} 变为 {pooled['acc']:.2%}，"
                     f"macro-F1 从 {individual['macro_f1']:.4f} 变为 {pooled['macro_f1']:.4f}，mel 召回率从 {individual['mel_recall']:.2%} 变为 {pooled['mel_recall']:.2%}。"
                     f"六个单模型中最高的验证 macro-F1 为 {best:.4f}。集成每张图需运行六个模型，验证集也已用于选轮次。[这次探索](results/01_pipeline/reference_diagnosis.json)仅比较验证表现，主实验仍逐模型、逐种子报告。")
    extension = Path(root)/'results/04_extensions'
    screen = read(extension/'screening.json')['runs']
    occ = read(extension/'occlusion.json')['models']
    weighted = read(extension/'weighted_cnn_s0/metrics.json')
    cm = np.asarray(weighted['confusion'])
    plain = np.asarray(records['cnn'][0]['confusion'])
    def cnn_count(method, field):
        return np.mean([screen[f'cnn_s{i}'][method][field] for i in range(3)])
    missed_less = cnn_count('fixed','false_negatives') - cnn_count('test','false_negatives')
    extra_flags = cnn_count('test','flagged') - cnn_count('fixed','flagged')
    blur_ci = occ['cnn']['blur']['top_minus_center']['ci95']
    black_gap = occ['cnn']['black']['top_minus_random']['mean']
    contrasts=read(Path(root)/'results/03_ablations/f1_contrasts.json')
    def interval(row):
        lo,hi=row['ci95']
        return f"[{lo:+.5f}, {hi:+.5f}]"
    pairs=contrasts['seed0_by_fraction']
    mean=lambda model,key:float(np.mean([r[key] for r in records[model]]))
    sd=lambda model,key:float(np.std([r[key] for r in records[model]],ddof=0))
    wide=ablation['wide_mlp']
    border=ablation['mask_border_cnn']
    center=ablation['mask_center_cnn']
    no_position=ablation['no_position_vit']
    position_test=read(Path(root)/'results/03_ablations/position_equivariance.json')
    margins={r['run']:r for r in read(Path(root)/'results/01_pipeline/validation_peak_margins.json')}
    mask_contrasts=read(Path(root)/'results/03_ablations/mask_contrasts.json')
    curves={m:[ablation[f'data_{m}_{f}']['macro_f1'] for f in (10,25,50)]+[records[m][0]['macro_f1']]
            for m in ('mlp','cnn','vit')}
    curve_rows=[]
    for i,fraction in enumerate([10,25,50,100]):
        curve_rows.append('| '+str(fraction)+'% | '+' | '.join(f'{curves[m][i]:.4f}' for m in ('mlp','cnn','vit'))+' |')
    crossings=[]
    for first,second in [('mlp','cnn'),('mlp','vit'),('cnn','vit')]:
        difference=np.array(curves[first])-np.array(curves[second])
        intervals=[f'{a}%—{b}%' for i,(a,b) in enumerate(zip([10,25,50],[25,50,100]))
                   if difference[i]*difference[i+1]<0]
        crossings.append(f'{display(first)}/{display(second)}：'+('、'.join(intervals)+'之间发生顺序交换' if intervals else '四个观测点之间未发生顺序交换'))
    clinical=[]
    confidence=[]
    for model,rows in calibration.items():
        matrix=np.mean([r['confusion'] for r in records[model]],axis=0)
        mistakes=sorted([(CLASSES[i],matrix[4,i]) for i in range(7) if i!=4],key=lambda p:-p[1])
        selected=[r['melanoma_selective80'] for r in rows]
        def average(key):
            return np.mean([r[key] for r in selected])
        clinical.append([display(model),f"{223-matrix[4,4]:.1f}",
                         '、'.join(f'{label} {count:.1f}' for label,count in mistakes[:2]),
                         f"{np.mean([r['raw_selective']['risk_at_80pct'] for r in rows]):.2%}",
                         f"{average('referred_melanoma'):.1f}",
                         f"{average('accepted_melanoma_false_negatives'):.1f}",
                         f"{average('accepted_melanoma_false_positives'):.1f}"])
        conf=np.mean([r['mean_confidence'] for r in rows])
        raw=np.mean([r['raw']['ece'] for r in rows])
        scaled=np.mean([r['scaled']['ece'] for r in rows])
        confidence.append([display(model), f"{conf:.4f}", f"{mean(model,'acc'):.4f}",
                           f"{raw:.4f}", f"{scaled:.4f}", f"{scaled-raw:+.4f}"])
    vit_selected=[r['melanoma_selective80'] for r in calibration['vit']]
    vit_miss=np.mean([r['accepted_melanoma_false_negatives'] for r in vit_selected])
    vit_accepted=np.mean([r['accepted_melanoma'] for r in vit_selected])
    vit_fp=np.mean([r['accepted_melanoma_false_positives'] for r in vit_selected])
    rough=position_test['no_position_roughness']
    full_rough=position_test['full_position_roughness']
    observations='[12 张三联图](attribution_notes.md)中，热点与可见病灶粗略重合、部分重合、明显偏离的各有 4 张。每组高置信正确例恰好都来自 vasc，颜色与类别的影响混在一起，不能据此推算全部测试图的定位表现。CNN的1196号样本预测正确，但热点偏离左侧棕色病变；408号样本预测错误，热点仍部分覆盖病变；1585号mel被高置信度判为nv，最强热点在病灶右侧皮肤。它们直接反驳了“预测正确必然对应合理定位”或“热图落在病灶就代表分类正确”的读法。' if reviewed else '案例图与存档版本不同，旧版的目视分类不用于新结果。'
    content=f'''# 四题讨论

主实验报告三个种子的均值和总体标准差，消融固定种子 0。完整图表见[实验报告](report.md)。

## 1. 结构带来多少收益？

MLP、CNN、ViT的macro-F1分别为{mean('mlp','macro_f1'):.4f}±{sd('mlp','macro_f1'):.4f}、{mean('cnn','macro_f1'):.4f}±{sd('cnn','macro_f1'):.4f}、{mean('vit','macro_f1'):.4f}±{sd('vit','macro_f1'):.4f}。CNN与MLP的均值差为{mean('cnn','macro_f1')-mean('mlp','macro_f1'):+.4f}，ViT与CNN为{mean('vit','macro_f1')-mean('cnn','macro_f1'):+.4f}。CNN 对 MLP 的优势超过两者各自的种子标准差，ViT 与 CNN 的均值差则小于两者各自的种子标准差。两种空间模型的共同优势比它们之间的差距更稳定。

加宽MLP的参数量为{wide['params']:,}，seed0 macro-F1为{wide['macro_f1']:.4f}；对应窄MLP为{records['mlp'][0]['macro_f1']:.4f}、CNN为{records['cnn'][0]['macro_f1']:.4f}。容量增加带来的实际变化为{wide['macro_f1']-records['mlp'][0]['macro_f1']:+.4f}，与CNN仍有{records['cnn'][0]['macro_f1']-wide['macro_f1']:+.4f}的差距。宽窄 MLP 的差值区间为 {interval(contrasts['wide-narrow'])}。单纯增加参数未追平 CNN，加宽本身的收益仍有不确定性。

| 训练比例 | MLP | CNN | ViT |
|---|---|---|---|
{chr(10).join(curve_rows)}

{'；'.join(crossings)}。从 50% 到全量，MLP、CNN 和 ViT 分别增加 {curves['mlp'][3]-curves['mlp'][2]:+.4f}、{curves['cnn'][3]-curves['cnn'][2]:+.4f} 和 {curves['vit'][3]-curves['vit'][2]:+.4f}。MLP 的起点较低，但在最后一段仍有增长，CNN 已接近平台。

**交叉位置有多可靠？** 按测试图像真值分层配对重采样 5,000 次，固定种子 0 的权重，得到以下两组端点差值。每行给出 95% 百分位区间。

{table(['差值','训练比例','macro-F1 差','95% 区间'],[[label,f+'%',f"{pairs[key][f]['delta']:+.4f}",interval(pairs[key][f])] for key,label,levels in [('vit-mlp','ViT − MLP',['10','25']),('vit-cnn','ViT − CNN',['50','100'])] for f in levels])}

第一组的两个区间都跨零。第二组在 50% 时跨零，100% 时下界接近零。结果能定位观测点之间的排序变化，精确交叉点和跨种子稳定性仍需更多训练重复。[区间与重采样设置](results/03_ablations/f1_contrasts.json)

100%数据的seed0曲线上，ViT与CNN相差{curves['vit'][-1]-curves['cnn'][-1]:+.4f}；三个种子主表中的均值差为{mean('vit','macro_f1')-mean('cnn','macro_f1'):+.4f}。{'两者排序相反，直接显示了单种子排名对种子选择的敏感性。' if np.sign(curves['vit'][-1]-curves['cnn'][-1])!=np.sign(mean('vit','macro_f1')-mean('cnn','macro_f1')) else '两种统计口径下的排序一致，差值大小仍应结合种子波动解释。'}

这条曲线同时改变了样本量和优化步数：10%子集每轮5个完整batch，100%为54个，40轮分别约200和2160步。因此，曲线提供的是固定epoch预算的数据效率，样本信息量与更新次数的作用混合在一起。可检验的后续实验是固定2160次更新，沿用同一嵌套子集和增强，再比较三条曲线。如果小数据的性能明显上升，原差距含有优化不足的成分；若仍保留结构排序，空间先验的解释获得更多支持。

若改为同一训练时间或同一内存预算，当前参数量控制下的排名可能变化，因为CNN与ViT每步算子和数据管线开销不同。应先在相同设备上测稳定阶段的每步时间，再预先设定总秒数，给每种结构独立的验证选择机会；不能直接将40轮指标除以秒数当作新排名。预训练可能改善小数据下的特征质量，但这是基于已有特征复用的推断，本作业没有运行预训练实验；ImageNet尺度和皮肤镜28×28之间的分辨率与领域差异会影响收益，需在独立对照中验证。

## 2. 热图能说明什么？

{observations}

掩码模型从零训练：仅边框accuracy={border['acc']:.4f}、macro-F1={border['macro_f1']:.4f}；仅中心为{center['acc']:.4f}、{center['macro_f1']:.4f}；完整CNN seed0为{records['cnn'][0]['acc']:.4f}、{records['cnn'][0]['macro_f1']:.4f}。相对全部预测 nv，边框 CNN 新判对 {mask_contrasts['mask_border_cnn']['wins']} 张非 nv 图，同时丢掉 {mask_contrasts['mask_border_cnn']['losses']} 张原本能判对的 nv 图。它识别了 {border['confusion'][4][4]}/223 张 mel，却只识别了 {border['confusion'][3][3]}/23 张 df。边框包含背景，也可能含有延伸到边缘的病灶，因而高分提示外围信息与标签相关，不能仅凭这个实验把关联全部归因于采集泄漏。仅中心相对完整输入的accuracy变化为{center['acc']-records['cnn'][0]['acc']:+.4f}、macro-F1变化为{center['macro_f1']-records['cnn'][0]['macro_f1']:+.4f}；这组差异同时涉及信息裁切和重新训练。

边框实际保留约49%的像素。它相对多数类的accuracy提升为{mask_contrasts['mask_border_cnn']['accuracy_difference']:+.4f}，图像级配对bootstrap的95%区间为[{mask_contrasts['mask_border_cnn']['bootstrap_95pct'][0]:+.4f}, {mask_contrasts['mask_border_cnn']['bootstrap_95pct'][1]:+.4f}]。这个区间采用图像独立假设；患者分组缺失时，应把它解释为固定图像划分上的外围信息关联，纯背景泄漏需要排除边缘病灶像素后另行检验。

去位置编码ViT的macro-F1为{no_position['macro_f1']:.4f}，相对完整ViT seed0变化为{no_position['macro_f1']-records['vit'][0]['macro_f1']:+.4f}。该差值的区间为 {interval(contrasts['no_position-full'])}。{'在无位置编码的六例中，750 和 1491 号的响应集中在中央色斑，895 号仍突出左下角皮肤。' if reviewed else ''}图像内容相邻的 patch 可以具有相近的颜色和纹理，即使模型不读取坐标，映射回原图的权重也可能成片出现。

为检验这一解释，在同一批 32 张验证图上，计算每张 7×7 原始 rollout 的 84 对水平和垂直邻格权重差的平方均值，除以这 49 个权重随机重排时的期望值（样本方差的两倍）。比值小于 1 表示相邻格比随机排列更相似。无位置编码组有 **{rough['below_random']}/32** 张低于 1，中位数 {rough['median']:.3f}。完整 ViT 为 {full_rough['below_random']}/32 张，中位数 {full_rough['median']:.3f}。两组都保留了局部连续性，该统计量不涉及病灶边界。

额外的推理核验对验证集前32张图使用固定patch置换：无位置编码模型的logit最大变化为{position_test['no_position_logit_max_abs_diff']:.3g}，rollout按逆置换恢复后的最大变化为{position_test['no_position_rollout_unpermuted_max_abs_diff']:.3g}；有位置编码模型的logit最大变化为{position_test['full_position_logit_max_abs_diff']:.4f}。这检验了无位置模型对token排列的置换性质，同时说明把每个token的重要性放回其原始图像位置后，仍可能形成与内容相关的热区。该核验不使用测试标签，也不增加训练次数。

**热区能预测遮挡的后果吗？** 在[全验证集遮挡实验](figures/10_occlusion.png)中，模糊热区比随机模糊更能降低两个模型对原预测类别的置信度。但 CNN 的热区与中央区域相比，额外降幅的 95% 区间为 [{100*blur_ci[0]:+.2f}, {100*blur_ci[1]:+.2f}] 个百分点，跨过零。ViT 受中央模糊的影响更大。局部细节对分类有用，热图在这批图上未显示出超越固定中央区域的稳定优势。

CNN 换用黑块时，热区相对随机区域的额外降幅为 {black_gap*100:+.2f} 个百分点，方向反转。黑块会引入高对比度边缘。看到这一结果后，我补做了保持掩码形状的翻转对照，热区相对翻转区域的额外降幅为 {100*occ['cnn']['black']['top_minus_flipped']['mean']:+.2f} 个百分点。参照区域和填充方式都会影响判断，不能仅凭黑块实验确定模型关注了病灶。

若只补一条定位证据，我会对独立随机抽取的200张测试图绘制病灶ROI，标注者不看模型输出，计算热图落在ROI内的质量并以ROI面积归一化，与相同网格的随机热图和中心高斯图比较，按类别分层bootstrap区间。这个设计减少了挑选12张极端案例与中心偏置的影响，可直接检验热图与病灶边界的空间吻合程度。

## 3. 能进入社区医院做初筛吗？

**现有结果只支持离线比较。** 即使把最不确定的 20% 交给人工，ViT 每次仍在自动判读的约 {vit_accepted:.0f} 张 mel 中漏掉 {vit_miss:.1f} 张，约占 {vit_miss/vit_accepted:.1%}。整体错误率很难反映这个代价。

下表按三个种子取平均，计数单位为图像。“全量漏检”和“主要去向”统计全部 223 张 mel。其余列按原始置信度保留 1,604 张，转交 401 张，使用七分类 argmax 判断 mel。

{table(['模型','全量漏检','主要去向','保留集错误率','转交 mel','保留集漏检','保留集误报 mel'],clinical)}

以 ViT 为例，每批 2,005 张的平均代价可写为 **{vit_miss:.1f} × 单次漏检成本 + 401 × 单次转交成本 + {vit_fp:.1f} × 单次误报成本**。这是假定转交部分全部得到复核的简化计算。比较不同策略前，还需估计复核能力和复核后的漏检数。

{table(['模型','平均置信度','准确率','原 ECE','缩放后 ECE','ECE 变化'],confidence)}

三组平均置信度都低于准确率，整体偏保守。温度缩放降低了 ECE，七分类 argmax 和对应漏检数保持不变。全局 ECE 按样本占比分箱加权，数量最多的 nv 对结果影响很大。

CNN 与 ViT 的 macro-F1 分别为 {mean('cnn','macro_f1'):.4f} 和 {mean('vit','macro_f1'):.4f}，mel AUC 分别为 {mean('cnn','auc_mel'):.4f} 和 {mean('vit','auc_mel'):.4f}。两项排序相反。按未缩放的 mel 概率 ≥ 0.5 判阳性，ViT 的敏感度也只有 {np.mean([r['melanoma_raw']['sensitivity'] for r in calibration['vit']]):.1%}。后续应按患者分组，在验证集预先选定满足目标敏感度的阈值，再到外部机构检验漏检数与转交量。

**漏检减少多少，复核量增加多少？** 以 CNN 为例，改用验证集选出的 mel 阈值，与固定阈值 0.5 相比，每 2,005 张图平均少漏 {missed_less:.1f} 张，多标阳 {extra_flags:.1f} 张。若每个阳性都要复核，相当于每多检出一张 mel 需多复核约 {extra_flags/missed_less:.1f} 张图。这里的阳性含误报，转交量由阈值决定。前面的 80% 覆盖率规则则固定转交最不确定的 401 张，两个数不能相加。加权 CNN 在验证集达到 {screen['weighted_cnn_s0']['validation']['sensitivity']:.1%} 的敏感度，测试集只有 {screen['weighted_cnn_s0']['test']['sensitivity']:.1%}，验证目标无法保证在新样本上实现。[逐组记录](results/04_extensions/screening.json)

## 4. 最脆弱的一步与下一次训练

我最担心的是用验证集选择训练轮次。df在验证集中只有12张，单张召回的变化为1/12≈0.0833；macro-F1对各类等权，少量预测翻转会影响最优epoch。九次运行中，验证 macro-F1 最高两轮相差不足 0.005 的有 {sum(row['validation_peak_margin']<.005 for row in margins.values())} 次，详见[逐次记录](results/01_pipeline/validation_peak_margins.json)。

MLP seed0的最优epoch={margins['mlp_s0']['best_epoch']}、次优epoch={margins['mlp_s0']['second_epoch']}，两者验证macro-F1仅差{margins['mlp_s0']['validation_peak_margin']:.6f}；seed2对应间隔为{margins['mlp_s2']['validation_peak_margin']:.6f}。间隔较小意味着少数验证预测的变化就可能改变最佳轮次。不过，ViT 种子 1 的间隔达到 {margins['vit_s1']['validation_peak_margin']:.4f}，测试 macro-F1 仍超差。要判断最佳轮次是否真的改变，需要教师的逐轮验证记录。

**加权训练的实际结果。** 我原先预计逆频率加权可以减少小类漏检。用同一个种子 0 复核，七分类正确识别的 mel 从 {plain[4,4]} 张增到 {cm[4,4]} 张，df 从 {plain[3,3]} 张增到 {cm[3,3]} 张。代价集中在 nv。原来判对 {plain[5,5]} 张，加权后只判对 {cm[5,5]} 张。另有 {cm[5,3]} 张 nv 被判成 df。模型一共报出 {cm[:,3].sum()} 张 df，精确率只有 {cm[3,3]/max(1,cm[:,3].sum()):.2%}。balanced accuracy 从 {records['cnn'][0]['bacc']:.4f} 升至 {weighted['bacc']:.4f}，macro-F1 却下降了 {records['cnn'][0]['macro_f1']-weighted['macro_f1']:.4f}。我会保留原 CNN 作为基线。[加权混淆矩阵](results/04_extensions/weighted_cnn_s0/metrics.json)

**下一次只改一个因素。** 我会保留逆频率权重，把标签平滑从 0.1 降为 0。当前[加权交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)会向每一类分配 0.1/7 的平滑目标，再乘以该类权重。即使真值是 nv，df 的平滑项系数也达到 0.1/7 × 12.51 ≈ 0.179，接近 nv 目标项系数 (0.9 + 0.1/7) × 0.213 ≈ 0.195。这个计算提示平滑与大权重共同放大了 df 的影响。训练前已用固定小批量独立核对损失与梯度。下一次先检查平滑关闭后非真值类的目标系数是否归零，再比较验证集 nv→df 数、df 精确率和 macro-F1。预期 df 误报减少、精确率提高。如果误报仍多，就应重新检验逆频率权重本身是否过强。

{extra}

## 结果适用范围

所有观察均限于课程固定划分和28×28输入。患者级相关性、类别不平衡与采集伪影的影响详见report.md。本文引用的方法和数据来源、AI使用及具体纠错过程均在报告末尾列出。
'''
    (Path(root)/'analysis.md').write_text(content,encoding='utf-8')
