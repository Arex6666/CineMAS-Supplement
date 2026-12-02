# Algorithm and interface reference

API implementation: `code-2`. Numerical core: `core-1`.

## 1. Policy and value network

The network accepts a 25-dimensional state. The policy and value heads share two fully connected layers with 48 and 32 units and tanh activations. The policy head returns softmax probabilities for seven actions; the value head returns one scalar. Computation uses float64 and seeded initialization.

`network.act(state, rng)` returns the action index, its log probability at collection, and the state value. The caller executes the action and supplies the reward and successor state.

## 2. State encoding

`encode_state` combines six quality scores with task context. Indices are zero-based. Quality scores use a 1–5 scale and are divided by five for the network. `revision_budget` specifies the decision budget.

| Index | Feature | Encoding |
|---|---|---|
| 0 | Story structure | Score / 5 |
| 1 | Character development | Score / 5 |
| 2 | Thematic expression | Score / 5 |
| 3 | Dialogue quality | Score / 5 |
| 4 | Temporal consistency | Score / 5 |
| 5 | Text–video alignment | Score / 5 |
| 6 | Steps used | step_count / revision_budget |
| 7 | Steps remaining | (revision_budget − step_count) / revision_budget |
| 8–11 | Fairy tale, science fiction, history, suspense | Genre one-hot vector, in this order |
| 12 | Difficulty | easy=0; moderate=0.5; hard=1 |
| 13–17 | Analytical, imaginative, conservative, detail-oriented, risk-taking | Personality-condition one-hot vector, in this order |
| 18–24 | Previous action | Action one-hot vector in the order listed below |

The initial previous action is `None`, represented by seven zeros. Personality is policy context; the reward interface receives preference ratings separately.

## 3. Actions

| ID | Identifier | Operation |
|---|---|---|
| 0 | revise_story_structure | Revise story structure |
| 1 | revise_character_development | Revise character development |
| 2 | revise_thematic_expression | Revise thematic expression |
| 3 | revise_dialogue_quality | Revise dialogue quality |
| 4 | revise_temporal_consistency | Revise temporal continuity |
| 5 | revise_text_video_alignment | Revise text–video alignment |
| 6 | stop | End the current revision episode |

## 4. Reward interfaces

```text
overall_reward(technical_quality, human_preference)
R = 0.6 × technical_quality + 0.4 × human_preference

script_reward(format_score, style_score, content_score)
R_script = 0.2 × format_score + 0.3 × style_score + 0.5 × content_score
```

These functions calculate separate expressions. The general interfaces accept caller-provided scores on comparable scales. The API implementation applies them as follows:

1. The director rates the current script and production plan on six 1–5 dimensions. Technical quality is their mean, transformed to 0–1 using `(score−1)/4`.
2. After each revision action, a human inspects the current artifact and supplies a 1–5 preference rating. The same transformation maps it to 0–1. The rating and rater identifier are recorded with the transition.
3. The PPO step reward is `0.6 × technical_quality + 0.4 × human_preference`. The stop action evaluates the current artifact.
4. `R_script` combines the director's format, style, and content scores on their original 1–5 scale for script stopping checks. It is not added as a further weighted term in the overall reward.

These normalization and interface rules describe this API implementation. External evaluation services may supply compatible scores through the same interfaces.

## 5. Optimization settings

| Parameter | Value |
|---|---:|
| Discount gamma | 0.97 |
| GAE lambda | 0.95 |
| Policy clipping half-width | 0.2 |
| Value clipping half-width | 0.2 |
| Entropy coefficient | 0.01 |
| Value-loss coefficient | 0.5 |
| Adam learning rate | 0.0007 |
| Adam beta1 / beta2 | 0.9 / 0.999 |
| Adam epsilon | 1e-8 |
| Maximum global gradient norm | 0.5 |
| Epochs per update | 6 |
| Minibatch size | 64 |

The parameter file retains caller-managed budgets: a target of 256 transitions per batch, 1,200 training episodes and 200 evaluation episodes per seed, and seeds 11, 29, 47, 71, and 101. `update()` optimizes a supplied trajectory batch. API commands use `--updates` and `--episodes-per-update` to set and record the actual invocation budget. Batches contain complete episodes, so transition counts depend on stopping actions and quality checks. Default budgets are not historical execution records.

## 6. From trajectory segments to updates

At collection, retain states, actions, rewards, successor states, termination flags, action log probabilities, and value estimates. Each continuous segment supplied to `update_from_segments` contains:

| Key | Meaning |
|---|---|
| states | State array of shape (N,25) |
| actions | Action indices, shape (N,) |
| rewards | Step rewards, shape (N,) |
| old_logps | Action log probabilities at collection, shape (N,) |
| old_values | Value estimates at collection, shape (N,) |
| terminated | 1 for genuine termination and 0 otherwise, shape (N,) |
| bootstrap_value | Value of the final successor state; zero after genuine termination |

Split segments at episode resets, calculate GAE separately, and then concatenate the update batch. Nonterminal truncations bootstrap from the successor value. Standardize advantages once across the batch; value targets retain the sum of unstandardized advantages and old values.

```text
delta_t = reward_t + gamma × (1 − terminated_t) × V_next − V_t
A_t = delta_t + gamma × lambda × (1 − terminated_t) × A_next
return_t = A_t + V_t
```

Shuffle indices once per epoch, visit every sample, and retain the final minibatch if it has fewer than 64 samples. The caller collects the next batch using the updated policy.

## 7. Losses and diagnostics

```text
ratio = exp(log_pi_current − log_pi_at_collection)
L_policy = −mean(min(ratio × A, clip(ratio, 1−epsilon, 1+epsilon) × A))
V_clip = V_old + clip(V − V_old, −value_clip, value_clip)
L_value = 0.5 × mean(max((V − return)^2, (V_clip − return)^2))
H = −mean(sum_a pi(a|s) × log(pi(a|s)))
L_total = L_policy + value_coef × L_value − entropy_coef × H
```

`update()` returns sample-weighted minibatch summaries for `total_loss`, `policy_loss`, `value_loss`, `entropy`, `approx_kl`, and `clip_fraction`. The caller can record them by update index. `approx_kl` is the sample mean log-probability difference and can be negative in a finite sample.

## 8. Environment and API configuration

`settings.py` uses `python-dotenv` to read `.env`, falling back to `.example.env`; `--env-file` selects an explicit file. Process environment variables override file values. `OPENAI_API_KEY` authenticates OpenAI requests. Kling uses `KLING_API_KEY`, or a JWT generated from `KLING_ACCESS_KEY` and `KLING_SECRET_KEY`.

| Configuration | Default or purpose |
|---|---|
| OPENAI_MODEL | gpt-4o-2024-08-06 |
| CREATIVE_TEMPERATURE / ANALYTICAL_TEMPERATURE | 0.7 / 0.2 |
| MAX_REVISION_ROUNDS | 3; allowed range 1–3 |
| MAX_SCHEMA_REPAIRS | 1 repair per artifact |
| OPENAI_EMBEDDING_MODEL | text-embedding-3-small |
| KNOWLEDGE_TOP_K | 3 retrieved entries |
| API_TIMEOUT_SECONDS / API_MAX_RETRIES | 120 / 2 |
| MAX_OUTPUT_TOKENS | 4096 |
| KLING_MODEL / KLING_MODE | kling-v1-6 / std |
| KLING_DURATION_SECONDS / KLING_ASPECT_RATIO | 5 / 16:9 |
| OUTPUT_DIR | ../output/cinemas_api_runs |

`public_config()` exposes only permitted runtime parameters and excludes credentials. API calls do not update foundation-model weights.

## 9. Agent workflow and Algorithm 1

The screenwriter produces a three-act script and character identifiers; the character designer supplies visual attributes; the storyboard artist creates ordered shots; the cinematographer supplies shot prompts, lighting, and transitions; and the director returns structured scores and revision suggestions. Pydantic schemas constrain data formats. Additional checks cover character references, scene order, and shot identifiers. Invalid outputs trigger repair requests and raise an error if the repair budget is exhausted.

The caller supplies a JSON knowledge list with `id`, `dimension`, and `text`. Dimensions are `story_structure`, `character_development`, `thematic_expression`, and `dialogue_authenticity`. Embeddings support cosine-similarity top-k retrieval. Retrieved entries and the revision direction inform upstream prompts; runs record the knowledge-file hash and retrieved identifiers.

| Action family | Calls |
|---|---|
| Structure, character, theme, dialogue | Update the script, then character design, storyboards, and cinematography prompts |
| Continuity, text–video alignment | Retain the script and character identifiers; update storyboards and cinematography prompts |
| Stop | Return the current artifact and end the episode |

Director ratings in this entry point have scope `production_plan`; continuity and alignment concern storyboard and cinematography plans. `--with-video` submits final shot prompts to Kling and stores task identifiers. `video-status` returns status and artifact links. Evaluation of completed videos must use the returned videos.

## 10. Artifact and training stopping rules

An artifact episode ends on a policy stop action, a successful script-quality check, or the three-round budget. Script acceptance requires structure, character, theme, and dialogue scores of at least 4.0, 3.8, 3.5, and 4.0, respectively, and a weighted script score above 4.0. An accepted initial draft is returned directly.

The three-round budget is treated as the end of a finite episode: the final step has `terminated=True` and no bootstrap. The general segment interface also supports nonterminal truncation with a successor-state value. API retries, schema repairs, and artifact revisions are counted separately.

`--updates` sets the number of training updates. Each update follows collection of complete episodes under the current policy, GAE calculation, and optimization. The next batch calls generation services again under the updated policy. If all initial drafts in a batch pass and no policy action occurs, the run ends and reports that no update was performed.

## 11. Checkpoints and run linkage

After each update, checkpoints save network parameters, Adam first- and second-moment states, the update index, random-generator state, and state/action encoding versions. NPZ loading disables pickle and validates structure, dimensions, and finite values. The current entry point selects the final update; it does not select a checkpoint by validation performance.

Generation with `ppo` requires a checkpoint that has completed an update; `feedback` selects revisions directly from scores. Training can restore optimizer and sampling states. Run manifests and evaluation rows record checkpoint SHA-256, run identifier, brief hash, artifact hashes, and evaluation scope. Training records checkpoint hashes and diagnostics per update. All runtime outputs must be stored outside the source distribution.
