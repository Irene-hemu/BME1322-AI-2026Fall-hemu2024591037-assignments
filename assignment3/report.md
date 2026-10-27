# Assignment 3: Blood Glucose Management Agent

## Overall design

Both agents use the identical 2,000 random-policy episodes generated with seed 2026. Part A estimates a tabular transition/reward model, then runs synchronous value iteration. Part B directly updates tabular Q values in the supplied transition order. `main.py` regenerates every number and figure below; the report text is part of its output, so the tables can never drift from the code.

## Part A: model learning + value iteration

For every `(s,a)`, I count successor states and sum rewards. Normalized counts give $\hat P(s'|s,a)$ and the reward mean gives $\hat R(s,a)$. An unvisited pair uses uniform successor probabilities and zero reward, making uncertainty explicit and keeping all API queries defined. Synchronous Bellman backups use $\gamma=0.9$ until the largest change is below `1e-4`.

Terminal handling is inferred from the data rather than assumed: a state entered only through `done=True` transitions ends the episode, so its value is frozen at 0 and it contributes no future term in any backup — the same `done` semantics Part B uses. B1 is the only such state in this dataset (all 2,000 done transitions lead to B1, and no episode hits the 200-step limit). B1's own rows still matter because `reset()` can start an episode there, so `get_policy("B1")` stays defined as the reset-start action.

![Visits](figures/visit_counts.png)

Figure 1 reveals sparse extreme-state pairs. The five least visited pairs are B1/g=18, B1/i1=18, B1/w=28, B1/i2=29, B9/w=187. Every B1 row rests on only 18–29 visits (all from reset-B1 starts), while non-B1 pairs range up to 1348 visits.

| state | policy | $\hat V$(s) |
|---|---|---|
| B1 | g | 0.000 |
| B2 | g | 3.967 |
| B3 | w | 4.768 |
| B4 | i1 | 4.388 |
| B5 | i2 | 3.712 |
| B6 | i2 | 2.225 |
| B7 | i2 | 0.064 |
| B8 | i2 | -3.601 |
| B9 | i2 | -9.961 |

B1 is listed with $\hat V=0$ (terminal); its policy row is the reset-start action. In B4, the small insulin dose i1 is preferred because it pulls a slightly high glucose level toward B3 ($\hat V$ = 4.768) while the large dose i2 overshoots toward the hypoglycemic cliff and costs more; the model's $\hat Q$ margin of i1 over the best alternative is 0.597, and Part B's table shows the same ordering (i1 6.624 vs i2 6.029).

### Data-size ablation (500 evaluation episodes)

| episodes | mean return | B3 proportion | B3 incl. reset | B1 termination |
|---|---|---|---|---|
| 500 | 88.770 | 0.636 | 0.635 | 0.008 |
| 1000 | 88.770 | 0.636 | 0.635 | 0.008 |
| 2000 | 88.770 | 0.636 | 0.635 | 0.008 |

![Ablation](figures/model_ablation.png)

The three greedy policies are identical (verified state by state), so the evaluation metrics coincide — a saturation result, not a coincidence: even 500 episodes already pin down the actions this task needs. The value estimates underneath still move with sample size: the largest shift is at B9, $|\hat V_{500}-\hat V_{2000}|$ = 1.451 (-8.509 vs -9.961), and B2 moves by 0.418 (right panel of Figure 2). Sample size affects model estimation where data is sparse, but the argmax is stable long before the values are.

## Part B: Q-learning

For each offline transition, I apply `Q(s,a) += alpha * (r + gamma max Q(s',.) - Q(s,a))`; terminal transitions omit the future term because `done=True`. Q is initialized to zero and `learn()` samples no actions.

| state | w | g | i1 | i2 | greedy policy |
|---|---|---|---|---|---|
| B1 | -1.803 | 3.079 | -10.185 | -10.400 | g |
| B2 | 2.847 | 6.317 | -8.404 | -10.329 | g |
| B3 | 7.513 | 5.178 | 7.098 | 1.443 | w |
| B4 | 5.597 | 3.803 | 6.624 | 6.029 | i1 |
| B5 | 2.194 | 1.917 | 4.800 | 6.738 | i2 |
| B6 | 0.576 | -2.488 | 2.806 | 3.099 | i2 |
| B7 | -10.120 | -3.993 | -4.823 | 0.138 | i2 |
| B8 | -5.983 | -18.690 | -4.666 | -3.299 | i2 |
| B9 | -10.491 | -18.230 | -13.604 | -8.217 | i2 |

### Same-budget evaluation

| method | mean return | B3 proportion | B3 incl. reset | B1 termination |
|---|---|---|---|---|
| model + VI | 88.770 | 0.636 | 0.635 | 0.008 |
| Q-learning | 88.770 | 0.636 | 0.635 | 0.008 |

B3 proportion counts the states entered after each step (the reset state excluded; including it as one time step gives the fourth column, a difference below 0.001). The mean-return and termination columns coincide across the two routes because their greedy policies are identical at every nonterminal state (100% agreement) — the same policy evaluated by the same simulator must score the same. The routes still differ in what they estimate: Q values run systematically higher than $\hat V$ (e.g. B3/w 7.513 vs 4.768) because a constant $\alpha$=0.5 keeps bootstrap noise in the table, while the model route averages rewards and transitions before planning. A consistency check that outlives this coincidence: with terminal values frozen at 0, the model's $\hat Q$(B1,i2) = -10.400 matches Q-learning's -10.400 to three decimals.

| nonterminal state | model + VI | Q-learning | same action |
|---|---|---|---|
| B2 | g | g | yes |
| B3 | w | w | yes |
| B4 | i1 | i1 | yes |
| B5 | i2 | i2 | yes |
| B6 | i2 | i2 | yes |
| B7 | i2 | i2 | yes |
| B8 | i2 | i2 | yes |
| B9 | i2 | i2 | yes |

![Exploration](figures/exploration_curves.png)

Figure 3 averages five online-training seeds with a 50-episode moving window. Fixed $\epsilon$=0.3 barely improves across training (first window -13.75, last -10.08, a gain of 3.67): a third of all steps keep paying the exploration cost, and in this cliff environment random insulin/glucose actions end episodes early. Decay reaches a last-window return of 37.21 — a final-window gap of 47.30 — by keeping early exploration and shifting to near-greedy control later ($\epsilon$ decays by 0.995 per episode down to 0.05). This is Chapter 9's price of exploration made concrete.

## Discussion

The convergence conditions appear as broad but uneven random-policy coverage (all 36 `(s,a)` pairs visited, but B1's four rows have fewer than 30 visits each), bounded rewards and $\gamma<1$. The constant alpha is practical for this finite experiment, though a decreasing learning rate is the classical convergence assumption.

The hardest design decision was B1's dual semantics: an episode *enters* B1 only once and terminates, yet `reset()` can *start* there, so B1 both needs a policy and must have zero value. My first value iteration treated B1 as an ordinary state and bootstrapped a nonzero $\hat V$(B1) from the ~90 sparse reset-B1 rows, inflating $\hat Q$ of every cliff-reaching action by up to 1.59; the Q-learning table exposed it, because Part B's $\hat Q$(B1,i2) = -10.4 exactly equals the entering reward when the future term is correctly cut. Freezing terminal values at 0 aligned both routes to the same convention with no change to the greedy policy.

The two routes also fail differently under sparse coverage: the model's estimation error at a rare pair is systematic and value iteration broadcasts it into every upstream value (the $\hat V$ shifts of the ablation), whereas Q-learning's error stays in the under-sampled rows themselves — noisier in raw size (largest 500-vs-2000 table shift 7.40 at B8/g, against 1.45 for $\hat V$) but local, and washed out once those pairs gain visits. So a learned model is the better fit when the same experience must answer many planning queries or support replanning, while direct Q-learning is simpler and its failures are easier to localize when only a control policy is needed. A natural extension is function approximation on continuous glucose and patient features.
