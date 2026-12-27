// 旧记录的阅读版。只匹配整份审校记录的摘要，重跑或换题后使用新记录。
const checkpoint = (label, summary, ...steps) => ({label, summary, steps});
const editions = {
  // 16.1.3 反向传播计算示例，关闭思考的开发记录
  '0d8601fbf7a91e7cf935f8b7f99cc4e0ac9cc04bfe2ec8adebb785adbba0c527': {
    C01: checkpoint('交叉熵导数','教材给出的 −0.42 正确，但交叉熵导数漏了分子 $\\hat y-y$。按原式相乘只能得到 1。',
      ['从损失函数独立求导，再乘以 Sigmoid 导数','原式得到 1，独立求导得到 −0.42']),
    C02: checkpoint('损失值取整','用教材给出的预测值 0.58 计算，损失保留两位小数为 0.54。还需核对中间值的取舍。',
      ['计算负对数损失','用 0.58 得到约 0.54，用未舍入的预测值则约为 0.55']),
    C03: checkpoint('权重与预测值','验证脚本调试后仍未跑通，权重变化对预测值的影响还需人工核对。'),
    C04: checkpoint('隐藏层误差','按教材给出的参数计算，隐藏层误差约为 −0.05。此项仍保留待复核状态。',
      ['代入隐藏层激活值和输出层误差','计算结果为 −0.049476，保留两位小数为 −0.05'])
  },
  // 迭代加深搜索
  '9e735d32825ed67207ae7118a39f605bc997fc9bcb549eccf59825823c3a21df': {
    C01: checkpoint('展开次数','三组算例都对得上。要确认通式，还得解释每一层会重复展开几次。',
      ['按轮次累加展开次数','分支数为10、深度为5时，共展开123456次']),
    C02: checkpoint('额外开销','Agent标记了开销比，但它比较的是有限深度的比值和极限。两者有差距，不能据此判错。',
      ['分别用末层节点数和BFS总数作分母','深度为5时，IDS展开123456次，BFS展开111111次']),
    C03: checkpoint('能否找到解','有解时能不能找到，和无解时会不会停，是两个问题。这两组实验还不足以证明完备性。',
      ['分别试一棵有解的树和一个无解的环','树中找到了深度为3的解，环中试了10轮都没找到']),
    C04: checkpoint('时间复杂度','有解时，算例支持原文的复杂度估计。没有解时，该用哪个深度来估算？',
      ['比较搜索深度不同的几棵树','没有解时，展开次数还取决于搜索上限'])
  },
  // 拼图与构象
  '66d7dc33aff4b363327cff7f7939e4f16c8cdf28142a03297876fdcacda98e25': {
    C01: checkpoint('八数码可解性','这次枚举没跑完，无法用它确认有多少种排列可解。',
      ['尝试枚举九个格子的排列','沙箱拒绝执行，未得到计数结果']),
    C02: checkpoint('十五数码','四阶拼图的状态数约为$10^{13}$。这次只核对了数量级。',
      ['计算$16!/2$','约为$1.046\\times10^{13}$']),
    C03: checkpoint('二十四数码','五阶拼图约有$7.76\\times10^{24}$种状态。原文只估算了数量级。',
      ['计算$25!/2$','按最接近的十次幂估算，约为$10^{25}$']),
    C04: checkpoint('分子构象','按每个自由度取36个值来算，结果接近$10^{25}$。这个估算取决于怎样划分角度。',
      ['把6个位姿自由度和10个可旋转键一起计入','得到$36^{16}\\approx7.96\\times10^{24}$'])
  },
  // 贝尔曼期望方程
  'b2ebbdbd2e71e8eba796e4a9d6f2d179ab0c2e04322f1f5da7b3c99b01903aab': {
    C01: checkpoint('手术收益','按原文给定的奖励和状态价值，手术分支括号里的两项相加是101.2。',
      ['分开计算即时奖励和折扣后的收益','$40+61.2=101.2$']),
    C02: checkpoint('化疗收益','把化疗后的两种情况分别展开，常数项是31.2，状态价值的系数是0.63。',
      ['按两种结果的概率加权','稳定分支的即时奖励为0']),
    C03: checkpoint('治愈后还有收益吗','若治愈后就结束，转移时已经拿到100分，后续价值应为0。还要确认题目是否这样设定。',
      ['假设治愈后没有新收益','此时$V=0.9V$，解得$V=0$']),
    C04: checkpoint('方程的解','按原文列出的方程求解，保留一位小数确实是99.8。这个结果取决于原来的奖励设定。',
      ['合并常数项和含$V$的项','$V=87.2+0.126V$，解得$V\\approx99.77$'])
  },
  // k近邻
  'fb9d5c3002e6992de07071fa6100c3a7619cee1347e95b934cfd133bae88c0c7': {
    C01: checkpoint('选全部样本','取$K=n$时，这组数据的邻居均值就是全体均值。还需核对其他取值。',
      ['把所有样本都选作邻居','回归预测和全体均值都是2.5']),
    C02: checkpoint('重复样本','两个样本的特征一样、标签不同，算一个邻居还是两个？这会影响投票。',
      ['分别按样本编号和特征值计数','3个样本按特征去重后只剩2个']),
    C03: checkpoint('平票怎么办','票数相同，公式就选不出唯一的类别。后文另有平票规则，这次程序没跑通。',
      ['尝试列出平票时的类别顺序','沙箱拒绝执行，未得到投票结果']),
    C04: checkpoint('怎样找到标签','若保留样本编号$i$，就能从$\\mathbf{x}_i$找到$y_i$。只存特征值时还要说明怎么找。',
      ['检查求和时用什么索引标签','向量不能直接当下标，样本编号可以'])
  },
  // Q-Learning
  '282ff29d346f281a9f654d30f6028088fccc113c0f238023c67b8292e3d2fff1': {
    C01: checkpoint('收敛条件','下一段还提到了学习率。要判断这句话是否漏了条件，得把两段连起来读。',
      ['比较有无噪声时的学习过程','有噪声时，固定步长的估计值仍会波动']),
    C02: checkpoint('学习率怎么降','学习率一直减小就够了吗？如果降得太快，后面的更新可能补不回最初的误差。',
      ['比较几种学习率的累加结果','$1/t^2$逐渐减小，但总和有限']),
    C03: checkpoint('可选动作','下一步做不了的动作也参与了比较。只在可选动作里取最大值，目标就从6.4变成3.7。',
      ['分别从全部动作和可选动作中取最大值','两种算法得到的目标值相差2.7']),
    C04: {...checkpoint('回合结束时','回合结束后，目标值就是即时奖励2。照原式代入，会多算$0.9\\times10=9$。',
      ['保持奖励和表值不变，只切换终止条件','真正终止时，原式算出11，按前文应为2']),
      captions:[
        ['原式目标值','按前文计算','回合真正终止时，两种写法相差9。'],
        ['原式更新后','按前文更新后','同样的学习率下，多算的后续价值改变了更新结果。'],
        ['原式目标值','按前文计算','任务仍在继续时，两种写法一致。'],
        ['原式更新后','按前文更新后','任务仍在继续时，更新后的表值也相同。']
      ]}
  },
  // 条件概率
  'b4d7254853f3cc5d2f2ba13582f5cc12c1ada61193a81a940b7014c629b20e69': {
    C01: checkpoint('感染概率','把发烧和不发烧的感染者都算进去，感染概率是10%。这次只核对了表里的数。',
      ['把感染者对应的两格相加','$0.08+0.02=0.10$']),
    C02: checkpoint('发烧者的感染概率','已知发烧，分母就要用所有发烧者的概率0.23。算出来的感染概率约为34.8%。',
      ['先求发烧的概率，再取比值','$0.08/0.23=8/23$'],
      ['按原文保留三位有效数字','得到0.348，与原文一致']),
    C03: checkpoint('小数位数','0.348和0.35说的是同一个概率，只是保留的小数位数不同。',
      ['把$8/23$四舍五入到两位小数','得到0.35'],
      ['再用三组数据检查舍入结果','三组保留两位小数后都是0.35']),
    C04: checkpoint('边缘概率','固定一个变量，再对另一个变量求和。在这张表里，得到的两项概率相加为1。',
      ['按是否感染分别求和','$0.10+0.90=1$'])
  },
  // 距离度量
  '5cabb2df16c4fa2f7a54fb0ab6b8c89c8ec080edd193fca97652a9683500a477': {
    C01: checkpoint('距离与指数','三组例子里，$p=1$算出曼哈顿距离，$p=2$算出欧氏距离。通式仍需核对。',
      ['用不同指数计算三组向量的距离','两个特例都与原文相符']),
    C02: checkpoint('协方差矩阵','换成伪逆以后，不同的点之间距离也可能为零。还需要核对这种情况下的距离性质。',
      ['用秩为1的矩阵测试伪逆','所测点集满足三角不等式']),
    C03: checkpoint('三角不等式','这三个向量确实违反了三角不等式，恰好说明原文的提醒有道理。',
      ['比较直接距离和绕过第三点的距离','直接距离为1，另外两段加起来约为0.586']),
    C04: checkpoint('零向量','零向量会让余弦公式的分母变成零。原文已要求先处理这种情况。',
      ['分别代入零向量和非零向量','零向量的范数为0，无法直接相除'])
  }
};

async function editionFor(agent) {
  // Use the sorted API response as serialized by JS, including numeric normalization.
  if (!globalThis.crypto?.subtle || typeof TextEncoder === 'undefined') return {};
  const bytes = new TextEncoder().encode(JSON.stringify(agent));
  const hash = await crypto.subtle.digest('SHA-256',bytes);
  const key = Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,'0')).join('');
  return editions[key] || {};
}

function concise(text, limit) {
  const line = (text || '').trim();
  if (line.length === limit && !/[。！？.!?]$/.test(line)) return '';
  return line.replace(/^(?:⚠️?|✅|❌|✓)\s*/u,'');
}

function claimSummary(claim, copy, applied) {
  if (applied) return '修订后的写法通过了这组本地验算。';
  if (copy.summary) return copy.summary;
  const rounds = claim.ledger_rounds || [];
  const last = rounds.at(-1);
  const brief = concise(claim.plain_summary,45);
  if (claim.final_verdict === 'NEEDS_HUMAN') {
    if (!last) return '这次没有完整的验算记录，暂时无法判断。';
    if (last.var_map_check === 'FAIL') return '这次验算没能核对原句。请检查代码和输入条件。';
    if (brief && !/证据尚未满足核验要求|证据不足，仍需人工复核/.test(brief)) return brief;
    return concise(claim.falsifiable_question) || '这次验算还不能确定原句是否成立。';
  }
  if (brief) return brief;
  const evidence = concise(claim.evidence_summary);
  if (evidence && evidence.length<=100) return evidence;
  if (claim.final_verdict === 'VERIFIED') return '这次核对的结果与原文一致。';
  if (claim.final_verdict === 'ERROR') return 'Agent标记了这处问题，具体依据见下方记录。';
  return '这条记录还没有结论。';
}

function roundCopy(round, step, output, checkViolation) {
  if (step) return step;
  const action = {PYTHON_SANDBOX:'按原文条件验算', CROSS_SECTION_SEARCH:'查同版教材的前文', AUTHORITY_SEARCH:'查参考资料'};
  const brief = concise(round.experiment_summary) || action[round.action_type] || '核对原句';
  const checks = output.result?.checks || [];
  if (output.timed_out) return [brief, '验算超时，未得到完整结果'];
  if (output.exit_code != null && output.exit_code !== 0) return [brief, '程序未能跑完'];
  if (round.var_map_check === 'FAIL') return [brief, '还要核对代码和原句是否对应'];
  const result = concise(round.outcome_summary);
  if (result) return [brief,result];
  if (!checks.length) return [brief, '查看本轮记录'];
  if (checks.some(checkViolation)) return [brief, '这组输入下，两边的结果有差异'];
  return [brief, '这组输入下未发现差异'];
}
