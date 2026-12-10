# Air hockey: what we have learned

State on 2026-12-10. The full chronology with every number is in `log.md`. This file keeps only the lessons.

## Setup that works so far

- Learner: REPPO with the pathwise actor. Unconstrained, it plays: free4, 393M steps, greedy over 512 matches, 38.8% goals per point, 42.6% faults, penalty 5.14 per block. The penalty is far above the 1.5 rule.
- What made it play, after a night where nothing did:
  1. Entropy out of the critic target (`critic_entropy_scale: 0`). With entropy -22 and alpha near 0.3, the soft term sums to hundreds over the horizon, far outside the HL-Gauss support, so the critic pins at its edge and gives no reward gradient. Plain REPPO (free5) peaked at 21% goals in training around 98M, then collapsed: 4.3% goals deployed. One seed per arm.
  2. Alpha has to reach about 1e-4 to 1e-3, because one action moves the shaped return very little. `alpha_lr: 3e-3` instead of 3e-4 gets there by about 190M steps.
  3. Critic support [-4, 8] with 301 bins, so the shaped return fits.
  4. Faults charged at 1/3 point each (`every_fault`). Every third fault concedes a point over a 45,000-step game, but training episodes are 1,500 steps, so faults were nearly free.
- Process lesson: we tuned constraint methods for a night before checking that the unconstrained learner plays. Check that first, always.

## Control rate: probably the root problem

- Each action has a tiny, delayed effect. The literature calls it vanishing advantage at fine time steps (Tallec et al. 2019, action persistence, ACERAC).
- Our own 0.1 command filter (`action_rate`) made it much worse. We added it on 2026-12-09; it is not part of the challenge, which only interpolates cubically between 20 ms commands. It slowed every response to about 200 ms, it hid the velocity limit from the policy, and it caused every violation at the start of a point in our best constrained policies: the arm resets home and the filter commands up to 10 rad/s.
- The filter is also a hand-made safety layer, which goes against the thesis.
- Typical policy rates: 50 Hz in locomotion (PD targets, no filter), 20-50 Hz in manipulation, 10-30 Hz in real-robot learning. 50 Hz is fine without the filter.
- New default, not yet tested: `repeat: 4` (12.5 Hz decisions) with `action_rate: 1.0`. `Repeat` sums discounted reward and cost over the k steps, so the shaping still telescopes exactly. The recipe uses gamma^k per decision and a budget of points times k per block.
- Coloured exploration noise (pink, or between white and pink for on-policy learners; gSDE) is the orthogonal fix, keeping 50 Hz.

## Constraining deployability

- Formulation: a CMDP whose cost is the challenge's penalty points on every violating step. This provably bounds the per-block penalty (Proposition 1 in the paper). The exact per-block cost gives no learning signal.
- Termination on violations is wrong in a zero-sum game: a robot about to concede would foul on purpose to end the point.
- Charging the exploring policy (C-PG style, cpg1) met the budget (0.36-0.57 per block) but never learned to play, and relapsed at 315M. Hard limits plus exploration noise put a floor under its cost, the price must keep rising, the noise shrinks and nothing explores. This is Proposition 2 in the paper.
- The cost gradient swamps the tiny reward gradient even at price 0.05, so the price must start near zero (0.01) and grow slowly.
- The price must stay below about 12 for the pathwise actor. At 43-60 it followed the cost critic's errors and broke (KL above 1). Cap it at the Slater bound.

## TCO: constrain the deployed policy, explore for free

- Idea: in simulation, a violation during exploration harms nothing, and only the deployed (target) policy must obey the rules. So constrain the target and leave the behaviour policy free. This holds generally: DQN epsilon-greedy versus greedy, TD3 noise versus actor, SAC and REPPO samples versus mean, ES perturbations versus mean.
- Standard practice charges the behaviour. OmniSafe's DDPG-, TD3- and SAC-Lagrangian update the price from the episode cost of the noisy rollouts; the deterministic test cost is logged but unused.
- Loophole (Proposition 3): charging only the target while rewarding the behaviour lets the agent move its play into the uncharged noise. We saw it: in the first TCO run the mean froze while the noise scored. In tco0 the exploring policy scored 8-20% of points while the deployed mean scored 5.6% and broke the height band in every block. Value-based learners and deterministic actor-critics are consistent by construction; maximum-entropy learners need their reward on the target too.
- Related work, which leaves us an empirical and analytical contribution rather than a new algorithm:
  - C-PG (2506.05953) constrains the noisy policy and bounds the deterministic gap assuming Lipschitz costs. That bound is vacuous for indicator constraints.
  - D-PGPD (AAAI 2025) proves a zero duality gap for deterministic policies, with linear function approximation and no exploration noise.
- Deploying the mean is common practice (SB3 `deterministic=True`, rsl_rl `act_inference`), but SAC's own paper says the mean need not maximise return.
- REPPO holds entropy at a fixed target; it does not anneal the noise. The gap between noisy and mean policy is set by `target_entropy_scale`.

## The cost critic for the target

- It must evaluate the policy that does not collect the data: off-policy evaluation of the mean.
- What worked: a dueling split (V plus an advantage centred at the target action), trained in cost per step (1-gamma)Q, with Peng's Q(lambda=0.95) bootstrapping at the target action. In a branch test against the simulator it had the right sign and order, effects 2-3 times too large, and a per-state correlation of 0.4-0.6.
- What failed:
  - a monolithic Q_C: flat, wrong-signed action slope;
  - DAU's delta-t scaling: hard limits make one action worth O(1), not O(delta-t);
  - one-step TD: the level propagates too slowly;
  - a cost critic with 2 full-batch steps against the reward critic's 128 minibatch steps.
- The branch test is the right diagnostic: clone simulator states, perturb one action, roll out the deployed policy, and compare with the critic's prediction.
- The cost charge must sit inside REPPO's per-sample trust-region switch, otherwise it escapes the KL limit.

## Principles we settled on

- Entropy belongs to the policy update, not the objective. The critic estimates the game return; this is PPO's entropy bonus, and it converges to the same objective as alpha goes to 0.
- No hand-made safety layers: no IK, no filters, no projections. Constraints are learned through the budget.
- Kickstarting from a scripted expert would work, but it breaks the "rules are enough" thesis. If an expert is needed, use simulator search (MPPI on privileged state) rather than a script.
- Simulator speed is solved: the Warp/JAX port matches the official simulator to about 1e-4 and runs 5.5-7.7 times faster. The learner, not the simulator, sets the pace.

## Open

- Does 12.5 Hz without the filter play, and does it keep to the height band? No mean policy has kept to the band while playing so far.
- Then TCO on that setup, compared against charging the exploring policy.
- Decisions: the budget (1.0 used, rule 1.5), TCO naming, whether to remove `tcpo.py`.
- Everything is uncommitted in `/home/farr/boonta-air-hockey` (branch `air-hockey`).
