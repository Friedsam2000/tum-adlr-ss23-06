import sys
sys.path.insert(0, 'environments')
from environments.GridEnvironment import GridEnvironment



env = GridEnvironment()

observation, _ = env.reset()

for i in range(10000):
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    env.step(1)
    observation, _ = env.reset()

