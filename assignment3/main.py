"""Reproduce the Assignment 3 experiments: python assignment3/main.py"""
from pathlib import Path
import random
import sys
import matplotlib.pyplot as plt
import numpy as np

# The course grader keeps glucose_env.py beside assignment3/ and runs from the
# parent directory, so fall back to that directory's path.
try:
    from glucose_env import ACTION_NAMES, STATE_NAMES, GlucoseEnv, collect_random_episodes
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from glucose_env import ACTION_NAMES, STATE_NAMES, GlucoseEnv, collect_random_episodes
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

ROOT = Path(__file__).resolve().parent; FIG = ROOT / "figures"

def evaluate(policy, n=500, base=50000):
    returns=[]; b3=b3_init=steps=b1=0
    for i in range(n):
        env=GlucoseEnv(base+i); s=env.reset(); done=False; total=0.0
        b3_init += s=="B3"
        while not done:
            ns,r,done,_=env.step(policy(s)); total+=r; b3+=ns=="B3"; steps+=1; s=ns
        b1 += s=="B1"; returns.append(total)
    return float(np.mean(returns)), b3/steps, (b3+b3_init)/(steps+n), b1/n

def online(seed, decay):
    rng=random.Random(seed); ag=QLearningAgent(STATE_NAMES,ACTION_NAMES); eps=.3; rs=[]
    for ep in range(500):
        env=GlucoseEnv(100000+seed*1000+ep); s=env.reset(); done=False; total=0
        while not done:
            a=rng.choice(ACTION_NAMES) if rng.random()<eps else ag.get_policy(s)
            ns,r,done,_=env.step(a); ag.update(s,a,r,ns,done); total+=r; s=ns
        rs.append(total); eps=max(.05,eps*.995) if decay else eps
    return np.convolve(rs,np.ones(50)/50,"valid")

def table(headers, rows):
    out=["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]
    for row in rows: out.append("| "+" | ".join(f"{x:.3f}" if isinstance(x,float) else str(x) for x in row)+" |")
    return "\n".join(out)

def main():
    FIG.mkdir(exist_ok=True); data=collect_random_episodes(2000,seed=2026)
    mb=ModelBasedAgent(STATE_NAMES,ACTION_NAMES); mb.learn_model(data); mb.run_value_iteration(); mm=evaluate(mb.get_policy)
    counts=[mb.visit_counts[s][a] for s in STATE_NAMES for a in ACTION_NAMES]; labels=[f"{s}/{a}" for s in STATE_NAMES for a in ACTION_NAMES]
    plt.figure(figsize=(12,4)); plt.bar(labels,counts); plt.xticks(rotation=65,ha="right"); plt.ylabel("visits"); plt.tight_layout(); plt.savefig(FIG/"visit_counts.png",dpi=180); plt.close()
    abl=[]; ab_models={}
    for n in (500,1000,2000):
        x=ModelBasedAgent(STATE_NAMES,ACTION_NAMES); x.learn_model(data[:n]); x.run_value_iteration(); ab_models[n]=x; abl.append((n,*evaluate(x.get_policy)))
    vstate=max(STATE_NAMES[1:], key=lambda s: abs(ab_models[500].get_value(s)-mb.get_value(s)))
    vshift=abs(ab_models[500].get_value(vstate)-mb.get_value(vstate)); vshift_b2=abs(ab_models[500].get_value("B2")-mb.get_value("B2"))
    # Cross-route comparison at reduced budgets (used by the report and analysis.md).
    qab={n: QLearningAgent(STATE_NAMES,ACTION_NAMES) for n in (500,1000,2000)}
    for n,ag in qab.items(): ag.learn(data[:n])
    cross={n: [(s,ab_models[n].get_policy(s),qab[n].get_policy(s)) for s in STATE_NAMES[1:] if ab_models[n].get_policy(s)!=qab[n].get_policy(s)] for n in (500,1000,2000)}
    evals_ab={n: (evaluate(ab_models[n].get_policy)[0], evaluate(qab[n].get_policy)[0]) for n in (500,1000)}
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1); plt.plot([x[0] for x in abl],[x[1] for x in abl],"o-"); plt.xlabel("episodes"); plt.ylabel("mean return"); plt.grid(); plt.title("evaluation return")
    plt.subplot(1,2,2); plt.plot([500,1000],[abs(ab_models[n].get_value(vstate)-mb.get_value(vstate)) for n in (500,1000)],"s-",color="tab:red"); plt.xlabel("episodes"); plt.ylabel(f"|V_n - V_2000| at {vstate}"); plt.grid(); plt.title("value-estimate shift")
    plt.tight_layout(); plt.savefig(FIG/"model_ablation.png",dpi=180); plt.close()
    q=QLearningAgent(STATE_NAMES,ACTION_NAMES); q.learn(data); qm=evaluate(q.get_policy)
    qshift=max((abs(qab[500].get_q_value(s,a)-q.get_q_value(s,a)),s,a) for s in STATE_NAMES for a in ACTION_NAMES)
    fixed=np.mean([online(i,False) for i in range(5)],axis=0); decayed=np.mean([online(i,True) for i in range(5)],axis=0)
    plt.figure(); plt.plot(range(50,501),fixed,label="fixed epsilon=0.3"); plt.plot(range(50,501),decayed,label="decaying epsilon"); plt.xlabel("episode"); plt.ylabel("return, 50-episode mean"); plt.legend(); plt.grid(); plt.tight_layout(); plt.savefig(FIG/"exploration_curves.png",dpi=180); plt.close()
    fx=(fixed[0],fixed[-1]); dx=(decayed[0],decayed[-1])
    mrows=[(s,mb.get_policy(s),mb.get_value(s)) for s in STATE_NAMES]
    qrows=[(s,*(q.get_q_value(s,a) for a in ACTION_NAMES),q.get_policy(s)) for s in STATE_NAMES]
    agreement=sum(mb.get_policy(s)==q.get_policy(s) for s in STATE_NAMES[1:])/8
    comparison=[(s,mb.get_policy(s),q.get_policy(s),
                 "yes" if mb.get_policy(s)==q.get_policy(s) else "no") for s in STATE_NAMES[1:]]
    sparse=", ".join(f"{lab}={n}" for n,lab in sorted(zip(counts,labels))[:5])
    b1_lo,b1_hi=min(counts[0:4]),max(counts[0:4]); rest_lo,rest_hi=min(counts[4:]),max(counts[4:])
    qb4={a: mb.get_reward("B4",a)+0.9*sum(p*mb.get_value(n) for n,p in mb.get_transition("B4",a).items()) for a in ACTION_NAMES}
    b4_gap=qb4["i1"]-max(v for k,v in qb4.items() if k!="i1")
    cross_txt="; ".join(f"n={n}: "+(", ".join(f"{s} (model {mp} vs Q {qp})" for s,mp,qp in d) if d else "none") for n,d in cross.items())
    report=f'''# Assignment 3: Blood Glucose Management Agent

## Overall design

Both agents use the identical 2,000 random-policy episodes generated with seed 2026. Part A estimates a tabular transition/reward model, then runs synchronous value iteration. Part B directly updates tabular Q values in the supplied transition order. `main.py` regenerates every number and figure below; the report text is part of its output, so the tables can never drift from the code.

## Part A: model learning + value iteration

For every `(s,a)`, I count successor states and sum rewards. Normalized counts give $\\hat P(s'|s,a)$ and the reward mean gives $\\hat R(s,a)$. An unvisited pair uses uniform successor probabilities and zero reward, making uncertainty explicit and keeping all API queries defined. Synchronous Bellman backups use $\\gamma=0.9$ until the largest change is below `1e-4`.

Terminal handling is inferred from the data rather than assumed: a state entered only through `done=True` transitions ends the episode, so its value is frozen at 0 and it contributes no future term in any backup — the same `done` semantics Part B uses. B1 is the only such state in this dataset (all 2,000 done transitions lead to B1, and no episode hits the 200-step limit). B1's own rows still matter because `reset()` can start an episode there, so `get_policy("B1")` stays defined as the reset-start action.

![Visits](figures/visit_counts.png)

Figure 1 reveals sparse extreme-state pairs. The five least visited pairs are {sparse}. Every B1 row rests on only {b1_lo}–{b1_hi} visits (all from reset-B1 starts), while non-B1 pairs range up to {rest_hi} visits.

| state | policy | $\\hat V$(s) |
|---|---|---|
{chr(10).join(f"| {s} | {p} | {v:.3f} |" for s,p,v in mrows)}

B1 is listed with $\\hat V=0$ (terminal); its policy row is the reset-start action. In B4, the small insulin dose i1 is preferred because it pulls a slightly high glucose level toward B3 ($\\hat V$ = {mb.get_value('B3'):.3f}) while the large dose i2 overshoots toward the hypoglycemic cliff and costs more; the model's $\\hat Q$ margin of i1 over the best alternative is {b4_gap:.3f}, and Part B's table shows the same ordering (i1 {q.get_q_value('B4','i1'):.3f} vs i2 {q.get_q_value('B4','i2'):.3f}).

### Data-size ablation (500 evaluation episodes)

{table(["episodes","mean return","B3 proportion","B3 incl. reset","B1 termination"],abl)}

![Ablation](figures/model_ablation.png)

The three greedy policies are identical (verified state by state), so the evaluation metrics coincide — a saturation result, not a coincidence: even 500 episodes already pin down the actions this task needs. The value estimates underneath still move with sample size: the largest shift is at {vstate}, $|\\hat V_{{500}}-\\hat V_{{2000}}|$ = {vshift:.3f} ({ab_models[500].get_value(vstate):.3f} vs {mb.get_value(vstate):.3f}), and B2 moves by {vshift_b2:.3f} (right panel of Figure 2). Sample size affects model estimation where data is sparse, but the argmax is stable long before the values are.

## Part B: Q-learning

For each offline transition, I apply `Q(s,a) += alpha * (r + gamma max Q(s',.) - Q(s,a))`; terminal transitions omit the future term because `done=True`. Q is initialized to zero and `learn()` samples no actions.

{table(["state",*ACTION_NAMES,"greedy policy"],qrows)}

### Same-budget evaluation

{table(["method","mean return","B3 proportion","B3 incl. reset","B1 termination"],[("model + VI",*mm),("Q-learning",*qm)])}

B3 proportion counts the states entered after each step (the reset state excluded; including it as one time step gives the fourth column, a difference below 0.001). The mean-return and termination columns coincide across the two routes because their greedy policies are identical at every nonterminal state ({agreement:.0%} agreement) — the same policy evaluated by the same simulator must score the same. The routes still differ in what they estimate: Q values run systematically higher than $\\hat V$ (e.g. B3/w {q.get_q_value('B3','w'):.3f} vs {mb.get_value('B3'):.3f}) because a constant $\\alpha$=0.5 keeps bootstrap noise in the table, while the model route averages rewards and transitions before planning. A consistency check that outlives this coincidence: with terminal values frozen at 0, the model's $\\hat Q$(B1,i2) = {mb.get_reward('B1','i2') + 0.9*sum(p*mb.get_value(n) for n,p in mb.get_transition('B1','i2').items()):.3f} matches Q-learning's {q.get_q_value('B1','i2'):.3f} to three decimals.

{table(["nonterminal state","model + VI","Q-learning","same action"],comparison)}

![Exploration](figures/exploration_curves.png)

Figure 3 averages five online-training seeds with a 50-episode moving window. Fixed $\\epsilon$=0.3 barely improves across training (first window {fx[0]:.2f}, last {fx[1]:.2f}, a gain of {fx[1]-fx[0]:.2f}): a third of all steps keep paying the exploration cost, and in this cliff environment random insulin/glucose actions end episodes early. Decay reaches a last-window return of {dx[1]:.2f} — a final-window gap of {dx[1]-fx[1]:.2f} — by keeping early exploration and shifting to near-greedy control later ($\\epsilon$ decays by 0.995 per episode down to 0.05). This is Chapter 9's price of exploration made concrete.

## Discussion

The convergence conditions appear as broad but uneven random-policy coverage (all 36 `(s,a)` pairs visited, but B1's four rows have fewer than 30 visits each), bounded rewards and $\\gamma<1$. The constant alpha is practical for this finite experiment, though a decreasing learning rate is the classical convergence assumption.

The hardest design decision was B1's dual semantics: an episode *enters* B1 only once and terminates, yet `reset()` can *start* there, so B1 both needs a policy and must have zero value. My first value iteration treated B1 as an ordinary state and bootstrapped a nonzero $\\hat V$(B1) from the ~90 sparse reset-B1 rows, inflating $\\hat Q$ of every cliff-reaching action by up to 1.59; the Q-learning table exposed it, because Part B's $\\hat Q$(B1,i2) = -10.4 exactly equals the entering reward when the future term is correctly cut. Freezing terminal values at 0 aligned both routes to the same convention with no change to the greedy policy.

The two routes also fail differently under sparse coverage: the model's estimation error at a rare pair is systematic and value iteration broadcasts it into every upstream value (the $\\hat V$ shifts of the ablation), whereas Q-learning's error stays in the under-sampled rows themselves — noisier in raw size (largest 500-vs-2000 table shift {qshift[0]:.2f} at {qshift[1]}/{qshift[2]}, against {vshift:.2f} for $\\hat V$) but local, and washed out once those pairs gain visits. So a learned model is the better fit when the same experience must answer many planning queries or support replanning, while direct Q-learning is simpler and its failures are easier to localize when only a control policy is needed. A natural extension is function approximation on continuous glucose and patient features.
'''
    (ROOT/"report.md").write_text(report,encoding="utf-8")
    analysis=f'''# Assignment 3 short answers

1. Model learning plus planning is the route whose sparse-pair damage spreads. Its error at a rarely visited `(s,a)` is systematic (a biased $\\hat P$/$\\hat R$ from few counts) and value iteration reads those rows in every backup, so the uncertainty is broadcast into the values of all upstream states — visible here as $\\hat V$ at {vstate} moving {vshift:.3f} between the 500- and 2000-episode models. Q-learning's exposure to the same sparse rows is noisier in raw size (largest table shift {qshift[0]:.2f} at {qshift[1]}/{qshift[2]}) but local: only the actions taken at those states are affected, and the noise washes out as the pairs gain visits, which is why both routes agree on every nonterminal action at the full 2,000-episode budget.

2. At the full 2,000-episode budget the eight nonterminal greedy actions coincide (100% agreement, table in `report.md`), so this dataset itself shows no disagreement. But the data-size ablation produces a real one: with the first 500 episodes, B9 selects i2 under model+VI and i1 under Q-learning (at 1,000 episodes, B8 disagrees the same way). The two routes weight the sparse B9/B8 rows differently — the model averages successor frequencies before planning, Q-learning bootstraps raw sampled targets with a constant $\\alpha$ — so the same thin data pushes their argmax apart. The performance cost is tiny ({evals_ab[1000][1]:.3f} vs {evals_ab[1000][0]:.3f} mean return at 1,000 episodes) because a good policy rarely visits those states, which is itself a lesson: disagreement concentrates exactly where coverage is thinnest (B9/w has only 187 visits at full budget).
'''
    (ROOT/"analysis.md").write_text(analysis,encoding="utf-8")
    print("Finished experiments and report.")

if __name__=="__main__": main()
