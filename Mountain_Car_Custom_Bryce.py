from gymnasium.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv
import numpy as np
import math


class NewReward(Continuous_MountainCarEnv):


# may not modify init, reset, etc
# may define additional utility functions
# goal, modify reward function for improved reward curve stability and learning


    '''
    def _height(self, xs):
        return np.sin(3 * xs) * 0.45 + 0.55
    '''
    

    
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



        reward = 0

        # Velocity dependent value in range: [e^(-2),1] 
        # When velocity is large approaches e^(-2), when velocity is small, approaches 1
        velocity_term = np.exp(-2 * np.abs(velocity) / self.max_speed)

        reward -= velocity_term
        reward -= 0.1 # penalty for every timestep. incentivize reaching the goal sooner!

        if terminated:
            reward = 100.0

        self.state = np.array([position, velocity], dtype=np.float32)

        if self.render_mode == "human":
            self.render()
        
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        
        return self.state, reward, terminated, False, {}