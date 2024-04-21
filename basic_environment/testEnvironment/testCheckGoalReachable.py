import sys
sys.path.insert(0, 'environments')
from environments.GridEnvironment import GridEnvironment

import cv2


env = GridEnvironment(num_obstacles=5)

observation, _ = env.reset()

while True:
    env.render()
    env.reset()

