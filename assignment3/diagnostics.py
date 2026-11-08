"""Controlled follow-up experiments; simulator access uses reset/step only."""
import random
import numpy as np
from q_learning import QLearningAgent
from glucose_env import GlucoseEnv, STATE_NAMES, ACTION_NAMES, collect_random_episodes
from model_based import ModelBasedAgent


def model_budget_detail(data, models):
    """Track action margins and decompose the B9 value change across budgets."""
    reference = models[2000]
    rows = []
    for budget in (500, 1000, 2000):
        model = models[budget]
        margins = {}
        for state in STATE_NAMES:
            values = sorted((model.get_q_value(state, action) for action in ACTION_NAMES), reverse=True)
            margins[state] = values[0] - values[1]
        rows.append(dict(budget=budget, b9_visits=model.visit_counts['B9']['i2'],
                         b9_value=model.get_value('B9'), margins=margins,
                         b9_action_values={action: model.get_q_value('B9', action) for action in ACTION_NAMES},
                         b9_reward=model.get_reward('B9', 'i2'),
                         b9_transition=model.get_transition('B9', 'i2'),
                         policy=[model.get_policy(state) for state in STATE_NAMES]))
    small = models[500]
    p = small.get_transition('B9', 'i2')
    pref = reference.get_transition('B9', 'i2')
    decomposition = [
        small.get_reward('B9', 'i2') - reference.get_reward('B9', 'i2'),
        small.gamma * sum((p[state] - pref[state]) * reference.get_value(state) for state in STATE_NAMES),
        small.gamma * sum(p[state] * (small.get_value(state) - reference.get_value(state)) for state in STATE_NAMES),
    ]
    early = ModelBasedAgent(STATE_NAMES, ACTION_NAMES)
    early.learn_model(data[:200])
    early.run_value_iteration()
    return dict(rows=rows, b9_decomposition=decomposition,
                early_budget=200, early_policy=[early.get_policy(state) for state in STATE_NAMES])


def additional_experiments(data, models, evaluate, trained_runs):
    full = models[2000]
    drift = []
    for n, fitted in models.items():
        tv = [sum(abs(fitted.get_transition(s,a)[t]-full.get_transition(s,a)[t]) for t in STATE_NAMES)/2
              for s in STATE_NAMES for a in ACTION_NAMES]
        reward = [abs(fitted.get_reward(s,a)-full.get_reward(s,a)) for s in STATE_NAMES for a in ACTION_NAMES]
        drift.append([n, float(np.mean(tv)), max(tv), float(np.mean(reward)),
                      max(abs(fitted.get_value(s)-full.get_value(s)) for s in STATE_NAMES)])
    # Freeze each trained table, then change only its evaluation action selection.
    frozen = []
    for run in trained_runs:
        agent, seed = run["agent"], run["seed"]
        metrics=[]
        for eps in (0.0, 0.3, 0.05):
            eval_rng=random.Random(70000+seed)
            def policy(s):
                return eval_rng.choice(ACTION_NAMES) if eval_rng.random()<eps else agent.get_policy(s)
            metrics.append(list(evaluate(policy,n=500,base=90000)))
        frozen.append(dict(decay=run["decay"], seed=seed, epsilon=run["epsilon"], metrics=metrics))
    class EpisodicModel(ModelBasedAgent):
        def _q(self,s,a,values):
            count=self.visit_counts[s][a]
            future=(sum(k*values[n] for n,k in self.continuation_counts[s][a].items())/count
                    if count else sum(values.values())/len(values))
            return self.rewards[s][a]+self.gamma*future
    episodic=EpisodicModel(STATE_NAMES,ACTION_NAMES)
    episodic.learn_model(data)
    episodic.run_value_iteration()
    terminal_comparison=dict(values=[episodic.get_value(s) for s in STATE_NAMES],
                             policy=[episodic.get_policy(s) for s in STATE_NAMES],
                             metrics=list(evaluate(episodic.get_policy)))
    # Episode-level uncertainty; occupancy is pooled over post-action observations.
    samples=[]
    discounted=[]
    for i in range(500):
        env=GlucoseEnv(50000+i)
        s,done,total,disc,t=env.reset(),False,0.,0.,0
        while not done:
            s,r,done,_=env.step(full.get_policy(s))
            total+=r
            disc+=0.9**t*r
            t+=1
        samples.append(total)
        discounted.append(disc)
    return dict(terminal_comparison=terminal_comparison,model_drift=drift,frozen_exploration=frozen,
                model_budget_detail=model_budget_detail(data, models),
                return_standard_error=float(np.std(samples,ddof=1)/np.sqrt(500)),
                discounted_evaluation_mean=float(np.mean(discounted)),
                training_lengths=dict(mean=float(np.mean([len(e) for e in data])),
                                      max=max(map(len,data)),b1_endings=sum(e[-1][3]=='B1' for e in data)))


def counterexample_detail(model, q, evaluate):
    """Separate the two action disagreements in the seed-5026 policies."""
    variants = []
    for changed in ((), ('B1',), ('B4',), ('B1', 'B4')):
        policy = {s: q.get_policy(s) if s in changed else model.get_policy(s) for s in STATE_NAMES}
        variants.append(dict(changed=list(changed), metrics=list(evaluate(policy.__getitem__))))
    return dict(variants=variants,
                b4_actions=[[a, model.visit_counts['B4'][a], model.get_q_value('B4', a), q.get_q_value('B4', a)]
                            for a in ACTION_NAMES])


def audit_agreement(data, model, q, evaluate):
    """Independently replay updates, compare action gaps and paired trajectories."""
    # A separate array implementation checks every Q entry without agent.update().
    index_s = {s: i for i,s in enumerate(STATE_NAMES)}
    index_a = {a: i for i,a in enumerate(ACTION_NAMES)}
    reference_q = np.zeros((9,4))
    counts = np.zeros((9,4,9))
    reward_sum = np.zeros((9,4))
    for episode in data:
        for s,a,r,t,done in episode:
            i,j,k=index_s[s],index_a[a],index_s[t]
            target=r if done else r+0.9*np.max(reference_q[k])
            reference_q[i,j]=0.5*reference_q[i,j]+0.5*target
            counts[i,j,k]+=1
            reward_sum[i,j]+=r
    visits=counts.sum(axis=2)
    transitions=counts/visits[:,:,None]
    rewards=reward_sum/visits
    v=np.zeros(9)
    for _ in range(1000):
        new=(rewards+0.9*np.einsum('iaj,j->ia',transitions,v)).max(axis=1)
        change=np.max(np.abs(new-v))
        v=new
        if change<1e-4:
            break
    actual=np.array([[q.get_q_value(s,a) for a in ACTION_NAMES] for s in STATE_NAMES])
    q_error=float(np.max(np.abs(reference_q-actual)))
    v_error=float(np.max(np.abs(v-[model.get_value(s) for s in STATE_NAMES])))
    assert q_error<1e-10 and v_error<1e-10
    def trace(policy, seed):
        env=GlucoseEnv(seed)
        s,done=env.reset(),False
        path=[]
        while not done:
            a=policy(s)
            t,r,done,_=env.step(a)
            path.append((s,a,r,t,done))
            s=t
        return path
    equal=0
    occupancy={s:0 for s in STATE_NAMES}
    b1_origins={}
    for seed in range(50000,50500):
        left,right=trace(model.get_policy,seed),trace(q.get_policy,seed)
        equal+=left==right
        for s,a,r,t,done in left:
            occupancy[s]+=1
            if done and t=='B1':
                b1_origins[(s,a)]=b1_origins.get((s,a),0)+1
    gaps=[]
    for s in STATE_NAMES:
        mv=[model.get_q_value(s,a) for a in ACTION_NAMES]
        qv=[q.get_q_value(s,a) for a in ACTION_NAMES]
        mm,qq=sorted(mv,reverse=True),sorted(qv,reverse=True)
        gaps.append([s,model.get_policy(s),mm[0]-mm[1],q.get_policy(s),qq[0]-qq[1],occupancy[s]])
    seeds=[]
    for base in (50000,60000,70000):
        seeds.append([base,*evaluate(model.get_policy,base=base),*evaluate(q.get_policy,base=base)])
    alternative_data=collect_random_episodes(2000,seed=5026)
    alternative_model=ModelBasedAgent(STATE_NAMES,ACTION_NAMES)
    alternative_model.learn_model(alternative_data)
    alternative_model.run_value_iteration()
    alternative_q=QLearningAgent(STATE_NAMES,ACTION_NAMES)
    alternative_q.learn(alternative_data)
    counterexample=dict(seed=5026,
        differences=[[s,alternative_model.get_policy(s),alternative_q.get_policy(s)]
                     for s in STATE_NAMES if alternative_model.get_policy(s)!=alternative_q.get_policy(s)],
        model_metrics=list(evaluate(alternative_model.get_policy)),
        q_metrics=list(evaluate(alternative_q.get_policy)))
    counterexample.update(counterexample_detail(alternative_model, alternative_q, evaluate))
    # A deliberately changed callback verifies that evaluation responds to actions.
    wait=evaluate(lambda s:'w')
    residual=max(abs(model.get_value(s)-max(model.get_q_value(s,a) for a in ACTION_NAMES)) for s in STATE_NAMES)
    assert residual < 1e-4
    return dict(bellman_residual=residual,counterexample=counterexample,reference_q_max_error=q_error,reference_vi_max_error=v_error,
                identical_trajectories=equal,action_gaps=gaps,evaluation_seed_groups=seeds,
                evaluation_b1_origins=[[s,a,n] for (s,a),n in sorted(b1_origins.items())],
                greedy_b1_probabilities={s:model.get_transition(s,model.get_policy(s))['B1'] for s in STATE_NAMES},
                wait_baseline=list(wait),b4_breakdown=[
                    [a,model.get_reward('B4',a),model.get_transition('B4',a)['B1'],
                     model.get_transition('B4',a)['B2'],model.get_transition('B4',a)['B3'],
                     model.get_q_value('B4',a)-model.get_reward('B4',a)] for a in ACTION_NAMES],
                model_action_values=[[model.get_q_value(s,a) for a in ACTION_NAMES] for s in STATE_NAMES])
