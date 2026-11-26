"""PPO training loop (owner: B, task B4). Use sb3-contrib MaskablePPO with env.action_masks.

Log every evaluated config with results.log_result(method="rl_joint", ...), track
n_configs_evaluated and wall-clock for the search-cost metric, and checkpoint the policy.
Ablations rl_weight_only / rl_act_only restrict ACTIONS to act_frac==0 / weight_frac==0.
"""


def train(evaluator, budget_frac: float, total_episodes: int, seed: int = 0):
    raise NotImplementedError("B4")
