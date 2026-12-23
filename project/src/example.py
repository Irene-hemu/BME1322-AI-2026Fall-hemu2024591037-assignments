"""Offline teaching example. The role replies are scripted, all calculations run locally."""
from .agent import prompts as p
from .agent.baseline import BaselineClaim, BaselineOutput

TITLE = "Q-Learning · 终止状态的更新目标"
CONDITION = "若本次转移真正终止，后续回报为零。若仅暂停采样，任务仍可继续。"
CLAIM = r"无论回合是否终止，目标值都取 $r+\gamma \max_{a'}Q(s',a')$。"
SECTION = "机器人到达终点得到 2 分。折扣因子为 0.9，下一状态表中仍存有最大值 10。\n\n" + CLAIM
CORRECTION = r"真正终止时目标值为 $r$，任务继续时为 $r+\gamma \max_{a'}Q(s',a')$。"
QUESTION = "真正终止时，表里残留的非零值会改变目标吗？"


def plan(patched):
    cases = [(True, 10), (False, 10), (True, -4)] if patched else [(True, 10), (False, 10)]
    expr = "reward if done else estimate" if patched else "estimate"
    code = f"""reward, gamma = 2, 0.9
checks = []
for done, q in {cases!r}:
    estimate = reward + gamma * q
    target = {expr}
    reference = reward + gamma * (0 if done else q)
    checks.append(dict(label=('终止' if done else '继续') + ' Q=' + str(q),
                       lhs=target, rhs=reference, relation='eq', legal=True,
                       nondegenerate=True, case_params=dict(terminated=done, q=q)))
result = dict(checks=checks, symbolic_applicable=False, symbolic_equivalence=False)"""
    return p.Plan(code_or_query=code, tested_params=dict(reward=2, gamma=0.9, q=10),
                  var_map="reward 为即时奖励，gamma 为折扣，q 为下一状态表值，done 表示真正终止。",
                  rationale="分别计算终止和继续两种情形。")


class TeachingExample:
    def complete(self, node, system, payload, schema, **options):
        target = dict(pid="P02", highlight_span=CLAIM, suspected_category="A",
                      falsifiable_question=QUESTION)
        if schema is BaselineOutput:
            reply = schema(claims=[BaselineClaim(**target, final_verdict="NEEDS_HUMAN",
                                evidence_summary="需确认终止后是否应当读取下一状态的表值。")])
        elif schema is p.Selection:
            reply = schema(claims=[p.Target(**target, priority="HIGH", route="RECOMPUTE",
                                           suspicion_hypothesis="公式未单独处理终止状态。")])
        elif schema is p.Plan:
            reply = plan("winning_code" in payload)
        elif schema is p.Balanced:
            reply = schema(object_check="NOT_APPLICABLE", var_map_check="PASS", basis="DIRECT",
                           support="继续时后续价值应计入目标。", challenge="终止后没有后续回报。",
                           impact="多计折扣后的表值。", risk="REVIEW", provenance=None,
                           verdict="ERROR", reason="在终止状态，原式得到 11，按前文约定应为 2。")
        elif schema is p.Sanity:
            reply = schema(target_claim_quantity="目标值", lhs_measured_quantity="原式",
                           rhs_measured_quantity="按终止条件复算", rhs_definition_quote=CONDITION,
                           heterogeneous_metric_injected=False, finding="KEEP", reason="比较同一转移。")
        elif schema is p.Revision:
            reply = schema(old_text=CLAIM, new_text=CORRECTION, mode="CORRECTION")
        elif schema is p.Decision:
            reply = schema(object_check="NOT_APPLICABLE", var_map_check="PASS", basis="DIRECT",
                           verdict="VERIFIED", reason="分支修订通过原反例与两组新增输入。")
        else:
            raise ValueError("Unexpected example request")
        return options["validator"](reply) if options.get("validator") else reply
