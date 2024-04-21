import numpy as np
import cv2
import gymnasium
from gymnasium import spaces
from collections import deque
from utility.CheckGoalReachable import a_star_search
from .Obstacle import Obstacle
import random

class GridEnvironment(gymnasium.Env):
    """Custom Environment that follows gym interface, now with static obstacle control"""
    metadata = {'render.modes': ['human']}
    action_space = spaces.Discrete(5)

    def __init__(self, grid_size=(24, 24), img_size=(120, 120), render_size=(480, 480), num_last_agent_pos=0,
                 draw_last_agent_pos_in_obs=False, num_frames_to_stack=2,
                 num_obstacles=9, size_grid_frame_info=0, static=True):
        super().__init__()
        self.static = static
        self.num_frames_to_stack = num_frames_to_stack
        self.frame_stack = deque(maxlen=num_frames_to_stack)
        self._assert_sizes(grid_size, img_size, render_size)
        self.draw_last_agent_pos_in_obs = draw_last_agent_pos_in_obs
        self.num_obstacles = num_obstacles
        self.size_grid_frame_info = size_grid_frame_info
        self.num_last_agent_pos = num_last_agent_pos
        self.grid_size = grid_size
        self.img_size = img_size
        self.render_size = render_size
        self.observation_space = spaces.Box(low=0, high=255,
                                            shape=(img_size[0], img_size[1], num_frames_to_stack),
                                            dtype=np.uint8)

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed)

        self._init_positions()
        self._spawn_obstacles()

        # Define last distance to goal
        self.old_dist = np.linalg.norm(np.array(self.agent_position) - np.array(self.goal_position))
        self.steps = 0
        self.timeout = 4 * (abs(self.agent_position[0] - self.goal_position[0]) +
                            abs(self.agent_position[1] - self.goal_position[1])) + 1

        # Clear and repopulate the frame stack
        self.frame_stack.clear()
        for _ in range(self.num_frames_to_stack):
            self.frame_stack.append(self.getImg())

        return self._getObservation(), {}

    def _move_obstacles(self):
        if not self.static:
            for obstacle in self.obstacles:
                obstacle.move(self.grid_size)

    def _spawn_obstacles(self):
        shapes = [np.array([[1, 1], [1, 0]]), np.array([[1]]), np.array([[1, 1, 1, 1]]), np.array([[1], [1], [1], [1]]),
                  np.array([[1, 1], [1, 1]]), np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]]),
                  np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])]
        self.obstacles = []
        num_obstacles = self.num_obstacles
        for _ in range(num_obstacles):
            shape = random.choice(shapes)
            obstacle_positions = self._generate_obstacle_block(shape)
            is_moving = not self.static and not any(
                abs(pos[0] - self.agent_position[0]) < 2 and abs(pos[1] - self.agent_position[1]) < 3
                for pos in obstacle_positions
            )
            direction = np.random.choice([0, 1, 2, 3]) if is_moving else None
            self.obstacles.append(Obstacle(obstacle_positions, shape, is_moving, direction))
        self.obstacle_positions = [position for obstacle in self.obstacles for position in obstacle.positions]



    def step(self, action):
        self.steps += 1

        # Move the agent
        self._move_agent(action)

        # Check if the agent hit an obstacle
        if self._check_obstacle_collision():
            return self._getObservation(), -1, True, False, {}

        # Move the obstacles
        self._move_obstacles()

        # Check if an obstacle hit the agent
        if self._check_obstacle_collision():
            return self._getObservation(), -1, True, False, {}

        # Check if the agent reached the goal
        if self._check_goal():
            return self._getObservation(), 1, True, False, {}

        # Check if the agent reached the timeout
        if self._timeout_check():
            return self._getObservation(), -1, False, True, {}

        # Evaluate the reward if the agent did not reach the goal or a timeout or hit an obstacle
        return self._getObservation(), self._evaluate_reward(), False, False, {}



    def close(self):
        cv2.destroyAllWindows()

    def getImg(self):
        # Create a base image to represent the grid with the dimensions of img_size
        base_image = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.uint8)  # Greyscale by default

        # Calculate scaling factors for drawing
        scale_x = self.img_size[0] // self.grid_size[0]
        scale_y = self.img_size[1] // self.grid_size[1]

        # Paint the agent, goal, and obstacles directly by setting pixel values
        # Agent at light grey (200), Goal at medium grey (150), Obstacles at dark grey (50)
        ax, ay = self.agent_position
        base_image[ax * scale_x:(ax + 1) * scale_x, ay * scale_y:(ay + 1) * scale_y] = 200
        gx, gy = self.goal_position
        base_image[gx * scale_x:(gx + 1) * scale_x, gy * scale_y:(gy + 1) * scale_y] = 150
        for pos in self.obstacle_positions:
            ox, oy = pos
            base_image[ox * scale_x:(ox + 1) * scale_x, oy * scale_y:(oy + 1) * scale_y] = 50

        # Convert the image to add an axis for stacking as greyscale
        return base_image[:, :, np.newaxis]

    def _getObservation(self):
        # Generate a new frame
        new_frame = self.getImg()

        # Add the new frame to the deque, automatically discarding the oldest frame if necessary
        self.frame_stack.append(new_frame)

        # Stack along the last axis to create a single array
        observation = np.concatenate(list(self.frame_stack), axis=2)
        return observation

    def _assert_sizes(self, grid_size, img_size, render_size):
        # assert that the grid size is smaller than the image size
        assert grid_size[0] <= img_size[0] and grid_size[1] <= img_size[
            1], "The grid size must be smaller than the image size or important information will be lost."

        # assert that render size and image size are multiples of the grid size
        assert img_size[0] % grid_size[0] == 0 and img_size[1] % grid_size[1] == 0, \
            "The image size must be a multiple of the grid size or important information will be lost."
        assert render_size[0] % grid_size[0] == 0 and render_size[1] % grid_size[1] == 0, \
            "The render size must be a multiple of the grid size or important information will be lost."

    def _init_positions(self):
        # create a deque to store the last agent positions
        self.last_agent_positions = deque(maxlen=self.num_last_agent_pos)
        # create history of agent positions and set to -1
        for _ in range(self.num_last_agent_pos):
            self.last_agent_positions.append([-1, -1])

        # set the agent position to a random position
        self.agent_position = [np.random.randint(0, self.grid_size[0]), np.random.randint(0, self.grid_size[1])]
        # set the goal position to a random position
        self.goal_position = [np.random.randint(0, self.grid_size[0]), np.random.randint(0, self.grid_size[1])]

        # make sure that the goal position is not the same as the agent position
        while self.goal_position == self.agent_position:
            self.goal_position = [np.random.randint(0, self.grid_size[0]), np.random.randint(0, self.grid_size[1])]

    def _generate_obstacle_block(self, shape):
        # Get the dimensions of the shape
        height, width = shape.shape

        while True:
            # Randomly choose the top-left position of this obstacle
            obstacle_position = [np.random.randint(0, self.grid_size[0] - (width - 1)),
                                 np.random.randint(0, self.grid_size[1] - (height - 1))]

            # Check if this obstacle collides with the agent or the goal
            collision = False
            obstacle_positions = []
            for i in range(width):
                for j in range(height):
                    if shape[j, i] == 1:
                        pos = [obstacle_position[0] + i, obstacle_position[1] + j]
                        # Check collision with agent or goal
                        if pos == self.agent_position or pos == self.goal_position:
                            collision = True
                        obstacle_positions.append(pos)
            if not collision:
                return obstacle_positions

    def _check_obstacle_collision(self):
        # check if the agent hit an obstacle
        for obstacle in self.obstacles:
            if self.agent_position in obstacle.positions:
                return True
        return False

    def _move_agent(self, action):
        # append the current agent position to the last agent positions
        self.last_agent_positions.append(self.agent_position.copy())

        if action == 0:  # up
            self.agent_position[0] = max(0, self.agent_position[0] - 1)
        elif action == 1:  # down
            self.agent_position[0] = min(self.grid_size[0] - 1, self.agent_position[0] + 1)
        elif action == 2:  # left
            self.agent_position[1] = max(0, self.agent_position[1] - 1)
        elif action == 3:  # right
            self.agent_position[1] = min(self.grid_size[1] - 1, self.agent_position[1] + 1)
        elif action == 4:
            pass

    def _check_goal(self):
        # check if the agent is at the goal position
        if self.agent_position == self.goal_position:
            return True
        else:
            return False

    def _timeout_check(self):
        # check if timeout is reached
        if self.steps >= self.timeout:
            return True
        else:
            return False

    def _evaluate_reward(self):
        # define new distance to goal
        new_dist = np.linalg.norm(np.array(self.agent_position) - np.array(self.goal_position))

        # if the agent is moving towards the goal, give a positive reward, if not, give a negative reward
        if new_dist < self.old_dist:
            reward = 0.025 * 2
        elif new_dist == self.old_dist:  # wall hit
            reward = -0.05 * 2
        else:
            reward = -0.025 * 2

        # set the new distance to the old distance
        self.old_dist = new_dist

        return reward

    def _check_goal_reachable(self, goal_position, agent_position, obstacle_positions):
        obstacle_positions = set(tuple(pos) for pos in obstacle_positions)
        check_goal_reachable = a_star_search(agent_position, goal_position, obstacle_positions, self.grid_size)
        if not check_goal_reachable:
            print("Goal is not reachable, resetting environment")
        # if check_goal_reachable:
        # print("Goal is reachable")
        return check_goal_reachable

    def get_current_frame_info(self):
        agent_pos = self.agent_position
        goal_pos = self.goal_position

        # Get neighboring cells
        neighbors_content = self.get_neighboring_cells_content(agent_pos)

        return {
            "agent_position": agent_pos,
            "goal_position": goal_pos,
            "neighboring_cells_content": neighbors_content
        }

    def get_neighboring_cells_content(self, position):

        distance = (self.size_grid_frame_info-1) // 2


        neighbors_content = [[0 for _ in range(2 * distance + 1)] for _ in
                             range(2 * distance + 1)]  # Initialize with 0 for 'no_obstacle'

        # Pre-calculate obstacle positions
        obstacle_positions = {(pos[0], pos[1]) for obstacle in self.obstacles for pos in obstacle.positions}

        for dx in range(-distance, distance + 1):
            for dy in range(-distance, distance + 1):
                x, y = position[0] + dx, position[1] + dy
                if 0 <= x < self.grid_size[0] and 0 <= y < self.grid_size[1]:  # Check bounds
                    # Check if the current cell corresponds to any obstacle's position
                    content = 1 if (x, y) in obstacle_positions else 0  # 'obstacle' if present else 'no_obstacle'
                    # Update the corresponding cell in the neighbors_content grid
                    neighbors_content[dx + distance][dy + distance] = content

        return neighbors_content

    def render(self, mode='human'):
        # Get the last frame from the deque
        img = self.getImg().copy()[:, :, 0]  # Take only the first channel as it's greyscale

        # Convert greyscale to BGR for display
        display_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Apply colors based on the intensity in the greyscale image:
        # Obstacles in red, goal in green, agent in blue
        display_img[img == 50] = [0, 0, 255]  # Red
        display_img[img == 150] = [0, 255, 0]  # Green
        display_img[img == 200] = [255, 0, 0]  # Blue

        # Resize the image for better visualization if necessary
        if self.render_size != self.img_size:
            display_img = cv2.resize(display_img, self.render_size, interpolation=cv2.INTER_NEAREST)

        # Display the image
        cv2.imshow('GridEnvironment', display_img)
        cv2.waitKey(1)  # Use a minimal delay to keep the window responsive