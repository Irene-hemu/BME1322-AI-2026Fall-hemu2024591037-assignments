"""Reproduce results: from the repository root, python assignment3/main.py."""
from pathlib import Path
import random
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from glucose_env import ACTION_NAMES, STATE_NAMES, GlucoseEnv, collect_random_episodes
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

FIG = ROOT / "figures"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 180})


def evaluate(policy, n=500, base=50000):
    returns, target, steps, terminal = [], 0, 0, 0
    for i in range(n):
        env = GlucoseEnv(base + i)
        state, done, total = env.reset(), False, 0.0
        while not done:
            state, reward, done, _ = env.step(policy(state))
            total += reward
            target += state == "B3"
            steps += 1
        terminal += state == "B1"
        returns.append(total)
    return float(np.mean(returns)), target / steps, terminal / n


def online(seed, decay):
    rng = random.Random(seed)
    agent = QLearningAgent(STATE_NAMES, ACTION_NAMES, alpha=0.1)
    epsilon, returns, greedy = 0.3, [], []
    for episode in range(500):
        env = GlucoseEnv(100000 + seed * 1000 + episode)
        state, done, total = env.reset(), False, 0.0
        while not done:
            action = rng.choice(ACTION_NAMES) if rng.random() < epsilon else agent.get_policy(state)
            successor, reward, done, _ = env.step(action)
            agent.update(state, action, reward, successor, done)
            state, total = successor, total + reward
        returns.append(total)
        if decay:
            epsilon = max(0.05, epsilon * 0.995)
        if (episode + 1) % 50 == 0:
            greedy.append(evaluate(agent.get_policy, n=200, base=80000)[0])
    return dict(curve=np.convolve(returns, np.ones(50) / 50, "valid"),
                greedy=np.array(greedy), agent=agent, epsilon=epsilon, seed=seed, decay=decay)


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name)
    plt.close()


def main():
    FIG.mkdir(exist_ok=True)
    data = collect_random_episodes(2000, seed=2026)
    models, qs, rows = {}, {}, []
    for budget in (500, 1000, 2000):
        model = ModelBasedAgent(STATE_NAMES, ACTION_NAMES)
        model.learn_model(data[:budget])
        model.run_value_iteration()
        q = QLearningAgent(STATE_NAMES, ACTION_NAMES)
        q.learn(data[:budget])
        models[budget], qs[budget] = model, q
        rows.append((budget, *evaluate(model.get_policy)))
    model, q = models[2000], qs[2000]
    counts = np.array([[model.visit_counts[s][a] for a in ACTION_NAMES] for s in STATE_NAMES])
    labels = [f"{s}/{a}" for s in STATE_NAMES for a in ACTION_NAMES]
    plt.figure(figsize=(11, 3.5))
    plt.bar(labels, counts.ravel(), color="#397a9e")
    plt.xticks(rotation=65, ha="right")
    plt.ylabel("Visits")
    save("visit_counts.png")

    plt.figure(figsize=(9, 3.5))
    plt.subplot(121)
    plt.plot([r[0] for r in rows], [r[1] for r in rows], "o-")
    plt.xlabel("Training episodes")
    plt.ylabel("Evaluation return")
    plt.subplot(122)
    for budget in (500, 1000):
        plt.plot(STATE_NAMES, [models[budget].get_value(s) - model.get_value(s) for s in STATE_NAMES], "o-", label=f"{budget} vs 2000")
    plt.axhline(0, color="grey", linewidth=0.7)
    plt.ylabel("Value difference")
    plt.legend()
    save("model_ablation.png")

    # Same transitions, one pass each; only the episode order changes.
    order_returns, disagreements, b3_values, order_policies = [], [], [], []
    for seed in range(20):
        shuffled = list(data)
        random.Random(seed).shuffle(shuffled)
        candidate = QLearningAgent(STATE_NAMES, ACTION_NAMES)
        candidate.learn(shuffled)
        order_returns.append(evaluate(candidate.get_policy)[0])
        order_policies.append({s: candidate.get_policy(s) for s in STATE_NAMES})
        disagreements.append(sum(candidate.get_policy(s) != model.get_policy(s) for s in STATE_NAMES[1:]))
        b3_values.append(candidate.get_q_value("B3", "w"))
    low_rate_returns = []
    for seed in range(20):
        shuffled = list(data)
        random.Random(seed).shuffle(shuffled)
        candidate = QLearningAgent(STATE_NAMES, ACTION_NAMES, alpha=0.1)
        candidate.learn(shuffled)
        low_rate_returns.append(evaluate(candidate.get_policy)[0])

    reference = {s: model.get_policy(s) for s in STATE_NAMES}
    interventions = []
    for state, action in (("B2", "w"), ("B3", "i1"), ("B4", "w"), ("B9", "i1")):
        policy = dict(reference)
        policy[state] = action
        interventions.append((state, action, *evaluate(policy.__getitem__)))

    training_rows = []
    for seed in (2026, 5026, 8026, 11026, 14026):
        sample = data if seed == 2026 else collect_random_episodes(2000, seed=seed)
        fitted = ModelBasedAgent(STATE_NAMES, ACTION_NAMES)
        fitted.learn_model(sample)
        fitted.run_value_iteration()
        direct = QLearningAgent(STATE_NAMES, ACTION_NAMES)
        direct.learn(sample)
        training_rows.append((seed, evaluate(fitted.get_policy)[0], evaluate(direct.get_policy)[0]))

    plt.figure(figsize=(10, 3.7))
    plt.subplot(121)
    for values, color, label in ((order_returns, "#b16435", "alpha = 0.5"),
                                 (low_rate_returns, "#397a9e", "alpha = 0.1")):
        plt.plot(range(20), values, "o-", color=color, label=label, markersize=4)
    plt.axhline(rows[-1][1], color="grey", linestyle="--", linewidth=0.8)
    plt.xlabel("Episode-permutation seed")
    plt.ylabel("Evaluation return")
    plt.legend()
    plt.subplot(122)
    plt.barh([f"{s}: {a}" for s, a, *_ in interventions],
             [r[2] for r in interventions], color="#397a9e")
    plt.axvline(rows[-1][1], color="grey", linestyle="--", label="Reference policy")
    plt.xlabel("Return after changing one action")
    plt.legend(loc="lower left")
    save("order_sensitivity.png")

    curves, greedy_curves, trained_runs = {}, {}, []
    plt.figure(figsize=(10, 3.7))
    for decay, label, color in ((False, "Fixed epsilon = 0.3", "#397a9e"), (True, "Decaying epsilon", "#b16435")):
        runs = [online(seed, decay) for seed in range(5)]
        trained_runs.extend(runs)
        curves[decay] = np.array([run["curve"] for run in runs])
        greedy_curves[decay] = np.array([run["greedy"] for run in runs])
        mean, std = curves[decay].mean(axis=0), curves[decay].std(axis=0)
        plt.subplot(121)
        plt.plot(range(50, 501), mean, label=label, color=color)
        plt.fill_between(range(50, 501), mean - std, mean + std, color=color, alpha=0.15)
        gmean, gstd = greedy_curves[decay].mean(axis=0), greedy_curves[decay].std(axis=0)
        plt.subplot(122)
        plt.plot(range(50, 501, 50), gmean, "o-", label=label, color=color, markersize=4)
        plt.fill_between(range(50, 501, 50), gmean - gstd, gmean + gstd, color=color, alpha=0.15)
    offline_ref = evaluate(model.get_policy, n=200, base=80000)[0]
    plt.subplot(121)
    plt.xlabel("Training episode")
    plt.ylabel("Return (50-episode moving mean)")
    plt.title("Behavior policy")
    plt.legend()
    plt.subplot(122)
    plt.axhline(offline_ref, color="grey", linestyle="--", linewidth=0.8, label="Offline model policy")
    plt.xlabel("Training episode")
    plt.ylabel("Greedy return (200 episodes)")
    plt.title("Greedy policy")
    plt.legend()
    save("exploration_curves.png")

    agreement = sum(model.get_policy(s) == q.get_policy(s) for s in STATE_NAMES[1:]) / 8
    policy_rows = [(s, model.get_policy(s), model.get_value(s), q.get_policy(s)) for s in STATE_NAMES]
    q_rows = [(s, *(q.get_q_value(s, a) for a in ACTION_NAMES)) for s in STATE_NAMES]
    sparse_rows = [
        (n, sum(models[n].visit_counts["B8"].values()), sum(models[n].visit_counts["B9"].values()),
         f"{models[n].get_policy('B8')}/{models[n].get_policy('B9')}",
         f"{qs[n].get_policy('B8')}/{qs[n].get_policy('B9')}")
        for n in (500, 1000, 2000)
    ]
    b4 = [(a, model.get_q_value("B4", a)) for a in ACTION_NAMES]
    fixed, decayed = curves[False].mean(axis=0), curves[True].mean(axis=0)
    fixed_greedy = greedy_curves[False].mean(axis=0)[-1]
    decayed_greedy = greedy_curves[True].mean(axis=0)[-1]
    fixed_gap, decayed_gap = fixed_greedy - fixed[-1], decayed_greedy - decayed[-1]
    evidence = {
        "training_seed": 2026, "evaluation_seed_base": 50000, "evaluation_episodes": 500,
        "model_ablation": rows, "main_model": evaluate(model.get_policy),
        "main_q_learning": evaluate(q.get_policy), "policy_agreement": agreement,
        "order_alpha_0.5": order_returns, "order_alpha_0.1": low_rate_returns,
        "order_policies": order_policies, "order_nonterminal_disagreements": disagreements,
        "single_action_interventions": interventions,
        "sparse_state_policies": sparse_rows,
        "sparse_action_counts": [
            [n, *(models[n].visit_counts[s][a] for s in ("B8", "B9") for a in ACTION_NAMES)]
            for n in (500, 1000, 2000)
        ],
        "training_seed_comparison": training_rows,
        "online_alpha": 0.1,
        "online_last_window_by_seed": {str(k): v[:, -1].tolist() for k, v in curves.items()},
        "online_final_greedy_by_seed": {str(k): v[:, -1].tolist() for k, v in greedy_curves.items()},
        "online_exploration_gap": {"False": fixed_gap, "True": decayed_gap},
    }
    from diagnostics import additional_experiments, audit_agreement
    from sparse_experiment import run_sparse_experiment, plot_sparse_experiment
    extra = additional_experiments(data, models, evaluate, trained_runs)
    evidence.update(extra)
    evidence["agreement_audit"] = audit_agreement(data, model, q, evaluate)
    evidence["local_sparse"] = run_sparse_experiment(data, model, q, evaluate)
    plot_sparse_experiment(evidence["local_sparse"], FIG / "local_sparse.png")
    gaps = evidence["agreement_audit"]["action_gaps"]
    x = np.arange(len(STATE_NAMES))
    plt.figure(figsize=(9, 3.5))
    plt.bar(x - .18, [r[2] for r in gaps], width=.36, label="Model + VI")
    plt.bar(x + .18, [r[4] for r in gaps], width=.36, label="Q-learning")
    plt.xticks(x, STATE_NAMES)
    plt.ylabel("Best minus second-best action value")
    plt.legend()
    save("action_gaps.png")
    evidence["policy_rows"] = policy_rows
    evidence["q_rows"] = q_rows
    evidence["b4_action_values"] = b4
    evidence["visit_counts"] = counts.tolist()
    evidence["transition_count"] = sum(map(len, data))
    evidence["order_b3_values"] = b3_values
    (ROOT / "results.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("Regenerated experiment results and figures.")


if __name__ == "__main__":
    main()
