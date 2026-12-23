function concise(text, limit) {
  const line = (text || '').trim();
  if (line.length === limit && !/[。！？.!?]$/.test(line)) return '';
  return line.replace(/^(?:⚠️?|✅|❌|✓)\s*/u,'');
}

function claimSummary(claim, applied) {
  if (applied) return '修订后的写法通过了这组本地验算。';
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

function roundCopy(round, output, checkViolation) {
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
