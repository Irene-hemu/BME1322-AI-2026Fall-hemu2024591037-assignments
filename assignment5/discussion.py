"""Numerical draft of the four required questions; all values come from saved runs."""
from pathlib import Path
import json

import numpy as np

from data import CLASSES


def write(root,records,calibration,ablation):
    mean=lambda model,key:float(np.mean([r[key] for r in records[model]]))
    sd=lambda model,key:float(np.std([r[key] for r in records[model]],ddof=0))
    wide=ablation['wide_mlp']
    border=ablation['mask_border_cnn']
    center=ablation['mask_center_cnn']
    no_position=ablation['no_position_vit']
    position_test=json.loads((Path(root)/'results/03_ablations/position_equivariance.json').read_text())
    margins={r['run']:r for r in json.loads((Path(root)/'results/01_pipeline/validation_peak_margins.json').read_text())}
    mask_contrasts=json.loads((Path(root)/'results/03_ablations/mask_contrasts.json').read_text())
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
        crossings.append(f'{first.upper()}/{second.upper()}：'+('、'.join(intervals)+'之间发生顺序交换' if intervals else '四个观测点之间未发生顺序交换'))
    clinical=[]
    for model in ('mlp','cnn','vit'):
        matrix=np.mean([r['confusion'] for r in records[model]],axis=0)
        mistakes=sorted([(CLASSES[i],matrix[4,i]) for i in range(7) if i!=4],key=lambda p:-p[1])
        rows=calibration[model]
        clinical.append(f"{model.upper()}的mel七分类召回均值为{matrix[4,4]/223:.4f}，平均每个种子"
                        f"{223-matrix[4,4]:.1f}/223例未判为mel，主要流向{mistakes[0][0]}（{mistakes[0][1]:.1f}例）"
                        f"和{mistakes[1][0]}（{mistakes[1][1]:.1f}例）；80%覆盖率下整体错误率均值为"
                        f"{np.mean([r['raw_selective']['risk_at_80pct'] for r in rows]):.4f}，"
                        f"接受部分仍平均漏检{np.mean([r['melanoma_selective80']['accepted_melanoma_false_negatives'] for r in rows]):.1f}例mel，"
                        f"另有{np.mean([r['melanoma_selective80']['referred_melanoma'] for r in rows]):.1f}例mel被转交。")
    confidence=[]
    for model in ('mlp','cnn','vit'):
        rows=calibration[model]
        conf=np.mean([r['mean_confidence'] for r in rows]); accuracy=mean(model,'acc')
        direction='自信不足' if conf<accuracy else '过度自信'
        confidence.append(f"{model.upper()}平均置信度{conf:.4f}、准确率{accuracy:.4f}，总体方向为{direction}；"
                          f"温度缩放后ECE由{np.mean([r['raw']['ece'] for r in rows]):.4f}变为"
                          f"{np.mean([r['scaled']['ece'] for r in rows]):.4f}。")
    content=f'''# 四题讨论

以下数值来源为results/summary.json及逐运行记录；三种子均值和标准差均使用ddof=0。观察与待检验的推断在各题内分别说明。

## 1. 结构带来多少收益？

MLP、CNN、ViT的macro-F1分别为{mean('mlp','macro_f1'):.4f}±{sd('mlp','macro_f1'):.4f}、{mean('cnn','macro_f1'):.4f}±{sd('cnn','macro_f1'):.4f}、{mean('vit','macro_f1'):.4f}±{sd('vit','macro_f1'):.4f}。CNN与MLP的均值差为{mean('cnn','macro_f1')-mean('mlp','macro_f1'):+.4f}，ViT与CNN为{mean('vit','macro_f1')-mean('cnn','macro_f1'):+.4f}。前者反映这组固定结构与训练协议下空间结构的收益；只有三个种子，不把它外推为所有CNN与所有MLP的差异，也不以“三个标准差”直接代替统计显著性检验。

加宽MLP的参数量为{wide['params']:,}，seed0 macro-F1为{wide['macro_f1']:.4f}；对应窄MLP为{records['mlp'][0]['macro_f1']:.4f}、CNN为{records['cnn'][0]['macro_f1']:.4f}。容量增加带来的实际变化为{wide['macro_f1']-records['mlp'][0]['macro_f1']:+.4f}，与CNN仍有{records['cnn'][0]['macro_f1']-wide['macro_f1']:+.4f}的差距。该对照只有一个种子，适合排查容量解释，不能单独估计加宽收益的不确定性。

| 训练比例 | MLP | CNN | ViT |
|---|---|---|---|
{chr(10).join(curve_rows)}

{'；'.join(crossings)}。这些交叉区间只来自相邻观测点的排序，不假设中间曲线为线性，也没有单种子的置信区间。MLP在10%到100%的变化为{curves['mlp'][-1]-curves['mlp'][0]:+.4f}，CNN为{curves['cnn'][-1]-curves['cnn'][0]:+.4f}，ViT为{curves['vit'][-1]-curves['vit'][0]:+.4f}。

100%数据的seed0曲线上，ViT与CNN相差{curves['vit'][-1]-curves['cnn'][-1]:+.4f}；三个种子主表中的均值差为{mean('vit','macro_f1')-mean('cnn','macro_f1'):+.4f}。{'两者排序相反，直接显示了单种子排名对种子选择的敏感性。' if np.sign(curves['vit'][-1]-curves['cnn'][-1])!=np.sign(mean('vit','macro_f1')-mean('cnn','macro_f1')) else '两种统计口径下的排序一致，差值大小仍应结合种子波动解释。'}

这条曲线同时改变了样本量和优化步数：10%子集每轮5个完整batch，100%为54个，40轮分别约200和2160步。因此，曲线提供的是固定epoch预算的数据效率，样本信息量与更新次数的作用混合在一起。可检验的后续实验是固定2160次更新，沿用同一嵌套子集和增强，再比较三条曲线。如果小数据的性能明显上升，原差距含有优化不足的成分；若仍保留结构排序，空间先验的解释获得更多支持。

若改为同一训练时间或同一内存预算，当前参数量控制下的排名可能变化，因为CNN与ViT每步算子和数据管线开销不同。应先在相同设备上测稳定阶段的每步时间，再预先设定总秒数，给每种结构独立的验证选择机会；不能直接将40轮指标除以秒数当作新排名。预训练可能改善小数据下的特征质量，但这是基于已有特征复用的推断，本作业没有运行预训练实验；ImageNet尺度和皮肤镜28×28之间的分辨率与领域差异会影响收益，需在独立对照中验证。

## 2. 热图能说明什么？

已检查的12张三联图及六张同图比较，逐例记录在[attribution_notes.md](attribution_notes.md)。CNN的1196号样本预测正确，但热点偏离左侧棕色病变；408号样本预测错误，热点仍部分覆盖病变；1585号mel被高置信度判为nv，最强热点在病灶右侧皮肤。它们直接反驳了“预测正确必然对应合理定位”或“热图落在病灶就代表分类正确”的读法。

掩码模型从零训练：仅边框accuracy={border['acc']:.4f}、macro-F1={border['macro_f1']:.4f}；仅中心为{center['acc']:.4f}、{center['macro_f1']:.4f}；完整CNN seed0为{records['cnn'][0]['acc']:.4f}、{records['cnn'][0]['macro_f1']:.4f}。与多数类accuracy0.6688比较时还要看macro-F1，才能排除主要靠nv获益。边框包含背景，也可能含有延伸到边缘的病灶，因而高分提示外围信息与标签相关，不能仅凭这个实验把关联全部归因于采集泄漏。仅中心相对完整输入的accuracy变化为{center['acc']-records['cnn'][0]['acc']:+.4f}、macro-F1变化为{center['macro_f1']-records['cnn'][0]['macro_f1']:+.4f}；这组差异同时涉及信息裁切和重新训练。

边框实际保留约49%的像素。它相对多数类的accuracy提升为{mask_contrasts['mask_border_cnn']['accuracy_difference']:+.4f}，图像级配对bootstrap的95%区间为[{mask_contrasts['mask_border_cnn']['bootstrap_95pct'][0]:+.4f}, {mask_contrasts['mask_border_cnn']['bootstrap_95pct'][1]:+.4f}]。这个区间采用图像独立假设；患者分组缺失时，应把它解释为固定图像划分上的外围信息关联，纯背景泄漏需要排除边缘病灶像素后另行检验。

去位置编码ViT的macro-F1为{no_position['macro_f1']:.4f}，相对完整ViT seed0变化为{no_position['macro_f1']-records['vit'][0]['macro_f1']:+.4f}。其rollout图与正式ViT采用相同归一化，视觉判断见逐图说明。无位置编码的全局token聚合仍可使用颜色和局部patch纹理，低分辨率任务不一定强烈依赖绝对位置；是否保留病灶形状信息，需要结合实际图解释，而不预先断言热图必然退化为噪声。

额外的推理核验对验证集前32张图使用固定patch置换：无位置编码模型的logit最大变化为{position_test['no_position_logit_max_abs_diff']:.3g}，rollout按逆置换恢复后的最大变化为{position_test['no_position_rollout_unpermuted_max_abs_diff']:.3g}；有位置编码模型的logit最大变化为{position_test['full_position_logit_max_abs_diff']:.4f}。这检验了无位置模型对token排列的置换性质，同时说明把每个token的重要性放回其原始图像位置后，仍可能形成与内容相关的热区。该核验不使用测试标签，也不增加训练次数。

若只补一条证据，我会对独立随机抽取的200张测试图绘制病灶ROI，标注者不看模型输出，计算热图落在ROI内的质量并以ROI面积归一化，与相同网格的随机热图和中心高斯图比较，按类别分层bootstrap区间。这个设计减少了挑选12张极端案例与中心偏置的影响，检验的是空间吻合；若进一步追问预测因果性，还需区域删除实验，且对黑色和模糊替换两种基线分别检查分布外伪影。

## 3. 能进入社区医院做初筛吗？

{' '.join(clinical)}

{' '.join(confidence)}

全局ECE描述七分类最大概率的平均校准，样本量由nv主导，不能代替mel的检出率。温度缩放保持argmax不变，因此不会修复七分类中的mel漏检；固定0.5的二分类阈值会受到缩放影响，敏感度与特异度必须分别核对。七分类macro-F1和mel AUC衡量不同目标，主表提供了可直接检查的排序对照，不能由其中一个指标推出另一个。

本实验CNN的macro-F1为{mean('cnn','macro_f1'):.4f}，ViT为{mean('vit','macro_f1'):.4f}；对应mel AUC却为{mean('cnn','auc_mel'):.4f}和{mean('vit','auc_mel'):.4f}，排序相反。因此，七分类macro-F1更高的模型并未同时给出更高的黑色素瘤排序性能。

现有实验支持继续做离线评估，缺少进入初筛流程所需的独立患者与外部机构验证。若把弃权改为转诊，80%覆盖率意味着本测试集约401/2005张需要转交，接受部分仍可能漏检mel。可把代价写为C_FN×接受部分mel漏检数+C_ref×转诊数+C_FP×接受部分假阳性数，各系数由实际流程确定。最影响决定的指标应是接受部分的mel漏检，而非整体风险曲线；后续应在独立验证队列预先选择满足目标敏感度的阈值，再固定到外部患者测试。

## 4. 最脆弱的一步与下一次训练

本流程最敏感的环节是验证集选epoch。df在验证集中只有12张，单张召回的变化为1/12≈0.0833；macro-F1对各类等权，少量预测翻转会影响最优epoch。MLP seed2在本机为0.4280且超出发布参考。同一环境直接运行教师函数、以及Python3.12/3.13两套解释器都给出相同结果。进一步直接运行零改动课程脚本及原始非持久DataLoader，40轮打印损失和验证F1、最终混淆矩阵及六项测试指标也全部一致，详见results/01_pipeline/reference_unmodified_comparison.json。发布F1为0.4615，差值为-0.033463；具体差异来源需结合教师原始环境和日志核实。

MLP seed0的最优epoch={margins['mlp_s0']['best_epoch']}、次优epoch={margins['mlp_s0']['second_epoch']}，两者验证macro-F1仅差{margins['mlp_s0']['validation_peak_margin']:.6f}；seed2对应间隔为{margins['mlp_s2']['validation_peak_margin']:.6f}。这些实际间隔说明检查点选择对少数验证预测有多敏感。对齐教师逐轮验证预测，可以进一步检验epoch切换是否解释发布值差异。

如果只允许再训练一次，我会对CNN增加由训练集计数确定的逆频率交叉熵权重，其余设置保持一致，以检查mel和df召回改善是否以nv准确率或校准恶化为代价。预期方向是提高少数类召回，幅度尚无实测依据。先检查权重顺序是否与七类编码一致，并用小批量手算带label smoothing的加权损失及梯度，再检查训练曲线和独立推理一致性；这些检查通过而收益未出现时，应修正“类别损失权重是主要瓶颈”的假设，而不继续围绕测试集改权重。

## 结果适用范围

所有观察均限于课程固定划分和28×28输入。患者级相关性、类别不平衡与采集伪影的影响详见report.md。本文引用的方法和数据来源、AI使用及具体纠错过程均在报告末尾列出。
'''
    (Path(root)/'analysis.md').write_text(content,encoding='utf-8')
