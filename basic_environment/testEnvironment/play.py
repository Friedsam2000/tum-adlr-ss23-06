import sys
import time  # Import the time module
sys.path.insert(0, 'environments')
from environments.GridEnvironment import GridEnvironment

import cv2

env = GridEnvironment()

observation, _ = env.reset()  # Modified to account for the reset method returning a tuple of (obs, info)
env.render()

while True:
    key = cv2.waitKey(0)
    if key == 82:  # up
        action = 0
    elif key == 84:  # down
        action = 1
    elif key == 81:  # left
        action = 2
    elif key == 83:  # right
        action = 3
    else:
        continue

    start_time = time.time()  # Start time before the frame is processed

    obs, reward, terminated, truncated, info = env.step(action)

    end_time = time.time()  # End time after the frame is processed
    frame_time = end_time - start_time  # Time taken to process the frame
    if frame_time > 0:
        fps = 1.0 / frame_time  # Frames per second
        print(f"FPS: {fps:.2f}")  # Print the FPS, formatted to two decimal places

    print("reward: ", reward)

    if terminated:
        if reward == 1:
            print("Goal reached")
        elif reward == -1:
            print("Obstacle hit")
        else:
            print("Error")

    if truncated:
        print("Timeout")

    if terminated or truncated:
        observation, _ = env.reset()  # Modified to account for the reset method returning a tuple of (obs, info)

    env.render()
