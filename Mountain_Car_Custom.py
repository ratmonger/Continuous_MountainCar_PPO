from gymnasium.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv
import numpy as np
import math


class NewReward(Continuous_MountainCarEnv):


# You may NOT modify __init__, reset, or any other methods already defined in Continuous_MountainCarEnv.
# You MAY define additional helper functions if needed.
# Your goal: Modify the reward calculation in the step() function
# to improve learning performance and stabilize the reward curve over training.

# HINT: Take a look at the original environment file for further understanding.


    def step(self, action: np.ndarray):
        position = self.state[0]
        velocity = self.state[1]
        force = min(max(action[0], self.min_action), self.max_action)

        velocity += force * self.power - 0.0025 * math.cos(3 * position)
        if velocity > self.max_speed:
            velocity = self.max_speed
        if velocity < -self.max_speed:
            velocity = -self.max_speed
        position += velocity
        if position > self.max_position:
            position = self.max_position
        if position < self.min_position:
            position = self.min_position
        if position == self.min_position and velocity < 0:
            velocity = 0

        # Convert a possible numpy bool to a Python bool.
        terminated = bool(
            position >= self.goal_position and velocity >= self.goal_velocity
        )


        #------------------------------------------#
        #------------MODIFY REWARD HERE------------#

        reward = 0
        if terminated:
            reward = 100.0
        reward -= math.pow(action[0], 2) * 0.1

        #------------------------------------------#
        #--------------END OF REWARD---------------#



        self.state = np.array([position, velocity], dtype=np.float32)

        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return self.state, reward, terminated, False, {}