# CineMAS PPO source supplement

Code version: `code-2`.

This directory provides source, API integration, configuration, and interfaces for the Director Agent's revision-selection policy. `network.py` and `ppo.py` retain the `core-1` numerical implementation. The API version adds five agent roles, knowledge retrieval, transition collection, a human-preference input interface, and checkpoint management.

The numerical core implements a shared actor–critic network, GAE, policy clipping, value clipping, entropy regularization, gradient clipping, and Adam. External foundation models are called through APIs; PPO updates only the director's policy/value network. Source, configurations, instructions, and tests are distributed here. Runtime outputs default to `../output/cinemas_api_runs/`.

## File guide

| File | Purpose |
|---|---|
| `.example.env`, `cinemas_ppo/settings.py` | Credential template, environment loading, runtime configuration |
| `cinemas_ppo/network.py` | Policy/value network, action sampling, clipped losses, analytic gradients |
| `cinemas_ppo/ppo.py` | GAE, batch validation, advantage normalization, PPO updates, Adam |
| `cinemas_ppo/interfaces.py` | 25-dimensional state, seven actions, two reward interfaces |
| `cinemas_ppo/api.py` | GPT-4o structured outputs, embeddings, and Kling submission/status requests |
| `cinemas_ppo/schemas.py` | Script, character, storyboard, cinematography, and evaluation schemas and cross-artifact checks |
| `cinemas_ppo/knowledge.py` | Vector retrieval from caller-supplied knowledge |
| `cinemas_ppo/workflow.py` | Agent coordination, revision execution, transition collection |
| `cinemas_ppo/training.py`, `cinemas_ppo/checkpoint.py` | Trajectory updates and network/Adam state persistence |
| `cinemas_ppo/cli.py`, `usage.py` | Configuration, generation, training, and video-status commands |
| `training_parameters.json` | Network/optimizer defaults, caller-managed budgets, reward weights |
| `ALGORITHM_AND_INTERFACES.md` | State, action, reward, training, and calling conventions |
| `tests/` | Numerical, protocol, and local workflow checks |
| `requirements.txt`, `requirements-dev.txt` | Runtime and test dependencies |

## Configure the APIs

Use Python 3.11 or later. From this directory:

```powershell
python -m pip install -r requirements.txt
Copy-Item -LiteralPath .example.env -Destination .env
```

Enter `OPENAI_API_KEY` in `.env`. For video generation, supply `KLING_API_KEY`, or both `KLING_ACCESS_KEY` and `KLING_SECRET_KEY`. Credentials authenticate requests and are excluded from run manifests.

Process environment variables take precedence over file values. The loader reads `.env`, falling back to `.example.env`. `--env-file` selects an explicit file. Keep the distributed credential template blank.

```powershell
python -B usage.py check-config
```

This checks configuration and reports whether credentials are set without making network requests. Defaults are `gpt-4o-2024-08-06`, creative temperature 0.7, analytical temperature 0.2, and at most three revision rounds. Runtime configuration records the selected models and service settings.

## Generate and revise

Prepare a UTF-8 brief and a JSON knowledge list. Replace the paths below with your files. Each knowledge entry has `id`, `dimension`, and `text`; allowed dimensions are specified in the interface reference.

```powershell
python -B usage.py generate --brief ../input/story.txt --knowledge-file ../input/knowledge.json --controller feedback
```

`feedback` selects revision directions from current scores. `ppo` selects actions with an updated policy and requires its checkpoint:

```powershell
python -B usage.py generate --brief ../input/story.txt --knowledge-file ../input/knowledge.json --controller ppo --checkpoint ../output/cinemas_api_runs/RUN_ID/checkpoints/update_0001.npz
```

The screenwriter, character designer, storyboard artist, cinematographer, and director perform generation, evaluation, and revision. Outputs undergo schema and entity-identifier checks. Schema repair and artifact revision have separate budgets. Structure, character, theme, and dialogue actions update the script and downstream artifacts; continuity and alignment actions update storyboards and cinematography prompts; stop ends the episode.

Add `--with-video` to submit final shot prompts to Kling and retain task identifiers. Query status and completed-artifact links with:

```powershell
python -B usage.py video-status --task-id YOUR_TASK_ID
```

## Train the director policy

Place one training brief in each `.txt` file of a caller-selected directory. This command performs two updates, collecting eight fresh episodes for each update:

```powershell
python -B usage.py train --briefs-dir ../input/train --knowledge-file ../input/knowledge.json --updates 2 --episodes-per-update 8 --seed 11 --rater-id rater01
```

After each action, inspect the displayed artifact file and enter a human-preference score from 1 to 5. The program links the rating to its action and records state, collection-time log probability, value, reward, and successor state. It updates from the collected batch and collects the next batch under the new policy. `--checkpoint` restores policy/value parameters, Adam, and random-generator state.

`--updates` determines training termination; the final update's checkpoint is selected. `--episodes-per-update` controls batch episodes. The 1,200/200 budgets in `training_parameters.json` remain caller-managed defaults and do not trigger an experiment automatically.

## Rewards and evaluation scope

Overall reward combines technical quality and human preference with weights 0.6/0.4. Script assessment combines format, style, and content with weights 0.2/0.3/0.5. In this API implementation, technical quality is the mean of the director's six scores, transformed by `(score−1)/4`; human preference uses the same transformation. Script assessment remains on the 1–5 scale for script-quality checks.

Director ratings have scope `production_plan`; continuity and alignment concern storyboards and cinematography plans. Completed Kling videos can support subsequent video evaluation. Human preference is supplied through the human-input interface.

## Runtime records

Each `run_id` stores configuration, API request identifiers, artifacts, trajectories, and internal evaluations. Training also records update diagnostics and checkpoints. Generation with a loaded policy links `run_id → checkpoint SHA-256 → artifact SHA-256 → evaluation`. `OUTPUT_DIR` must be outside the source distribution. These are records produced by future invocations, not included historical study records.

Applications can import the interfaces directly:

```python
from usage import create_trainer, update_from_segments
from cinemas_ppo import encode_state, overall_reward, script_reward

trainer = create_trainer(seed=11)
```

## Local verification

```powershell
python -m pip install -r requirements-dev.txt
python -B -m pytest tests -q -p no:cacheprovider
```

Tests cover the numerical core, environment loading and authentication headers, schema repair, agent temperatures, retrieval, revision budgets, human-reward combination, fresh collection after updates, checkpoint restoration, and artifact linkage. API tests use in-memory protocol responses and do not call paid services.

API references: [OpenAI structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat), [OpenAI embeddings](https://developers.openai.com/api/reference/resources/embeddings/methods/create), [Kling authentication](https://kling.ai/document-api/apiReference/commonInfo), [Kling video tasks](https://kling.ai/document-api/api/video/3-0-omni/text-to-video/legacy).
