from stable_baselines3.common.env_checker import check_env
from environments.GridEnvironment import GridEnvironment

env = GridEnvironment()
check_env(env, warn=True, skip_render_check=True)