"""Nested local thinning with fixed experience outside B8/B9."""
import random
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

FRACTIONS = (0.25, 0.5, 1.0)
RARE = ('B8', 'B9')


def nested_subsets(data, seed):
    groups = {}
    for ep, episode in enumerate(data):
        for t, transition in enumerate(episode):
            s, a = transition[:2]
            if s in RARE:
                groups.setdefault((s,a), []).append((ep,t))
    rng = random.Random(seed)
    ranked = {}
    for key, positions in sorted(groups.items()):
        positions = list(positions)
        rng.shuffle(positions)
        ranked[key] = positions
    result = {}
    previous = set()
    unchanged = [[t for t in episode if t[0] not in RARE] for episode in data]
    for fraction in FRACTIONS:
        retained = {pos for positions in ranked.values()
                    for pos in positions[:int(len(positions)*fraction)]}
        assert previous <= retained
        sample = [[t for j,t in enumerate(episode) if t[0] not in RARE or (i,j) in retained]
                  for i,episode in enumerate(data)]
        assert [[t for t in episode if t[0] not in RARE] for episode in sample] == unchanged
        assert len(sample) == len(data)
        if fraction == 1:
            assert sample == data
        result[fraction] = sample
        previous = retained
    return result


def run_sparse_experiment(data, full_model, full_q, evaluate):
    states, actions = full_model.states, full_model.actions
    baseline = {'model': [full_model.get_policy(s) for s in RARE],
                'q': [full_q.get_policy(s) for s in RARE]}
    cache = {}
    def measure(agent, method):
        policy = [agent.get_policy(s) for s in states]
        key = tuple(policy)
        if key not in cache:
            frozen = dict(zip(states, policy))
            cache[key] = list(evaluate(frozen.__getitem__))
        gaps = []
        for s in RARE:
            values = sorted([agent.get_q_value(s,a) for a in actions], reverse=True)
            gaps.append(values[0]-values[1])
        rare = [agent.get_policy(s) for s in RARE]
        return dict(policy=policy, rare_policy=rare, gaps=gaps, metrics=cache[key],
                    changed=sum(a!=b for a,b in zip(rare,baseline[method]))/2)
    records = []
    for sample_seed in range(5):
        subsets = nested_subsets(data, sample_seed)
        for fraction, sample in subsets.items():
            model = ModelBasedAgent(states, actions)
            model.learn_model(sample)
            model.run_value_iteration()
            measured_model = measure(model, 'model')
            counts = [[s,a,model.visit_counts[s][a]] for s in RARE for a in actions]
            for order_seed in (None,0,1,2,3):
                ordered = list(sample)
                if order_seed is not None:
                    random.Random(order_seed).shuffle(ordered)
                    # All observations, rewards and terminal flags remain unchanged.
                    assert Counter(t for ep in ordered for t in ep) == Counter(t for ep in sample for t in ep)
                    check = ModelBasedAgent(states, actions)
                    check.learn_model(ordered)
                    check.run_value_iteration()
                    assert check.transition_counts == model.transition_counts
                    assert all(abs(check.get_reward(s,a)-model.get_reward(s,a)) < 1e-12
                               for s in states for a in actions)
                    assert all(abs(check.get_value(s)-model.get_value(s)) < 1e-10 for s in states)
                    assert all(check.get_policy(s)==model.get_policy(s) for s in states)
                q = QLearningAgent(states, actions)
                q.learn(ordered)
                records.append(dict(sample_seed=sample_seed, fraction=fraction, order_seed=order_seed,
                                    counts=counts, model=measured_model, q=measure(q,'q')))
    summary = []
    for fraction in FRACTIONS:
        rows = [r for r in records if r['fraction']==fraction]
        original = [r for r in rows if r['order_seed'] is None]
        unique_q = [len({tuple(r['q']['rare_policy']) for r in rows if r['sample_seed']==seed})
                    for seed in range(5)]
        summary.append(dict(fraction=fraction,
            count_min=min(c[2] for r in original for c in r['counts']),
            count_max=max(c[2] for r in original for c in r['counts']),
            model_change=float(np.mean([r['model']['changed'] for r in original])),
            q_change=float(np.mean([r['q']['changed'] for r in original])),
            q_unique_mean=float(np.mean(unique_q)),
            q_return_min=min(r['q']['metrics'][0] for r in rows),
            q_return_max=max(r['q']['metrics'][0] for r in rows)))
    return dict(records=records,summary=summary,unique_evaluated_policies=len(cache),
                checks=dict(nesting=True,untargeted_unchanged=True,full_recovery=True,model_order_invariant=True))


def plot_sparse_experiment(result, path):
    rows = result['summary']
    x = np.arange(3)
    fig, axes = plt.subplots(1,2,figsize=(10,3.6))
    axes[0].bar(x-.18,[r['model_change'] for r in rows],width=.36,label='Model + VI')
    axes[0].bar(x+.18,[r['q_change'] for r in rows],width=.36,label='Q-learning')
    axes[0].set_ylim(0,1)
    axes[0].set_ylabel('Changed B8/B9 actions (original order)')
    axes[0].legend()
    axes[1].plot(x,[r['q_unique_mean'] for r in rows],'o-',color='#b16435',label='Q-learning')
    axes[1].axhline(1,color='#397a9e',linestyle='--',label='Model + VI')
    axes[1].set_ylim(.8,5.2)
    axes[1].set_ylabel('Distinct B8/B9 action pairs over 5 orders')
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x,['25%','50%','100%'])
        ax.set_xlabel('Retained samples per B8/B9 action')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
