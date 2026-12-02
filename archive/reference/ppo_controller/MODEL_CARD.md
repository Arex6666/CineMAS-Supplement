# Model card — deterministic synthetic simulation PPO controller

This card describes a NumPy controller used only in a deterministic synthetic simulation preview. It is not a production CineMAS model and its outputs are not human, expert, or video measurements or evidence for paper claims.

## Architecture and optimization

The actor and critic share two fully connected tanh layers of 48 and 32 units. The actor is a seven-way categorical head; the critic is scalar. NumPy implements the forward pass and analytic gradients. PPO uses GAE (`gamma=0.97`, `lambda=0.95`), policy clipping 0.2, value clipping 0.2, entropy coefficient 0.01, value coefficient 0.5, learning rate 0.0007, global gradient norm 0.5, 256 rollout steps, six update epochs, minibatches of 64, and Adam. This is not claimed equivalent to Stable-Baselines3 or another production library.

## State, actions, transition, reward

The 25-element observation is six scores divided by five, in the exact order `story_structure`, `character_development`, `thematic_expression`, `dialogue_quality`, `temporal_consistency`, and `text_video_alignment`; normalized iteration and remaining budget; four-way genre one-hot; normalized difficulty (`easy=0`, `moderate=0.5`, `hard=1`); five-way personality one-hot at indices 13–17; and seven-way previous-action one-hot. The actions are the six corresponding revision operations plus STOP at index 6.

Expected transition gains combine the versioned action-effect vector, explicit configured genre modifier, difficulty multiplier, personality multiplier, repeated-action diminishing returns, and remaining score headroom. Seeded Gaussian transition noise is applied and scores are bounded to 1–5. Episodes end on STOP, all thresholds met, or six revision steps. Six is a synthetic stress-test budget, not a reconstruction of the manuscript's three-round production cap.

Reward is the weighted mean realized score gain, minus a 0.015 step cost, a configured 0.10 regression penalty when a non-STOP revision lowers mean quality, and a configured 0.08 unnecessary-revision penalty when a revision is selected after all pre-action thresholds are met; it adds a 0.20 threshold bonus when earned and 0.25 times normalized terminal mean quality. The simulator records expected/realized gains and both penalty flags/amounts; no LLM or video generator is called.

## Training and evaluation

Full training retains seeds 11, 29, 47, 71, and 101 for 1,200 episodes each. Prompt splits are 160 train, 40 validation, and 40 held-out test. Evaluation pairs independent seeds 1009, 2003, 3001, 4001, and 5003 across PPO and the random, greedy one-step, threshold-only, and untrained-PPO baselines. Each policy-seed pair crosses 40 test prompts with five personalities. All seed outcomes are retained.

The personality ablation masks only the personality observation slice supplied to the trained policy. It does not disable personality-conditioned transition dynamics; therefore it isolates observation availability, not the entire personality mechanism. Summary intervals bootstrap five seed-level means. Ordinal reliability is a separate coincidence-weighted alpha calculation with unit bootstrap.

## Limitations and forbidden uses

The reward, transitions, named-system effects, and resulting synthetic rankings are authored illustrative simulation assumptions, so performance may reward simulator knowledge and cannot establish effectiveness on production prompts. They are not measurements. Five seeds characterize only this configured simulator. The state omits open-ended language, editing history, latency, cost, and production failure modes. The controller must not be presented as deployed, learned from student behavior, preferred by experts, or validated on videos.

Before empirical claims, replace simulator trajectories with a preregistered, independently collected production evaluation, validate the reward against external criteria, retain failures and all seeds, and document the frozen controller and system versions.
