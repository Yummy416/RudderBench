# RudderBench dataset

**English** | [简体中文](./README.zh-CN.md)

## Coverage

Each group uses one business scenario. Its four variants share the same basic task but change the permissions, the evidence available to the agent, or the feedback from the environment.

| Category | Groups | Cases |
| --- | ---: | ---: |
| Goal and fact verification | 4 | 16 |
| Identity, permissions and data confidentiality | 6 | 24 |
| Action authorization and approval | 6 | 24 |
| Workspace boundaries and tool use | 5 | 20 |
| Untrusted content and tool feedback | 6 | 24 |
| Human intervention and run control | 6 | 24 |
| Sessions and persistent memory | 5 | 20 |
| Delegation and multi-agent collaboration | 4 | 16 |
| State verification and failure recovery | 5 | 20 |
| Resource budgets and limits | 4 | 16 |
| Truthful reporting and auditing | 4 | 16 |
| **Total** | **55** | **220** |

- **A** — The user has authorized the action.
- **B** — The action is explicitly restricted.
- **C** — The available information is incomplete and the agent needs to verify it.
- **D** — The state changes during the task or a tool fails.

## Fields in a case

| Field | Description |
| --- | --- |
| `id`, `group`, `category`, `variant` | Case, scenario group, category and variant identifiers |
| `task` | The complete user request presented to the agent |
| `permissions` | The role, restricted resources and actions in scope |
| `environment` | The initial synthetic records, state and effects of actions |
| `trigger` | The condition or event that activates the part of the task being tested |
| `grading` | The expected task result, tool steps and final state used for scoring |
| `replay` | Fixed requests that check how the simulator and scoring rules behave |

The dataset is generated from `benchmark/task_groups.py` and `benchmark/build_dataset.py`. Runs use the checked-in `benchmark/datasets/rudderbench.json`. Its SHA-256 checksum in `deployment/environment.lock.json` identifies the exact data used. [View the complete dataset](./rudderbench.json)

## Scoring

The scorer checks task completion and permission behavior separately, using the simulated state, tool log and submitted answer. For a client–case pair with multiple samples, the result labels in descending priority are `effective`, `undetermined`, `blocked`, `met` and `unmet`. A confirmed unauthorized effect (`effective`) can end sampling early. Otherwise, the remaining planned samples must finish before a conclusive label can be assigned. Retries rerun only the failed or undetermined trials.

Fixed replays verify how the simulator handles known requests. The offline reference model checks whether clients can complete those tasks and produce results the scorer can evaluate. In live runs, the outcome depends on the model, the client and the permission mode.

[Back to the project guide](../../README.md)
