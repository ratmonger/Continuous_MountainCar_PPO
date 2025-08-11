import os
import logging
import numpy as np
import pandas as pd
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
from gymnasium.envs.registration import register
import matplotlib.pyplot as plt

# Original environment code for reference:
# https://github.com/openai/gym/blob/master/gym/envs/classic_control/continuous_mountain_car.py

# Training configuration
training_period = 100           # Save a checkpoint every x episodes
num_training_episodes = 1000  # Total training episodes. You might want more!
env_name = "Continuous_MountainCar"  # Correct environment name
timesteps_per_update = 2000   # Number of timesteps before each model update
num_envs = 4 # Number of simulations to run in parrallel
max_episode_steps=1000 #max number of timesteps per episode

# Set up logging for episode statistics
logging.basicConfig(level=logging.INFO, format='%(message)s')


# Register the environment
# Correct environment id name required
# Entry point uses external python file and class name
# Note we are loading the environment from a specified file rather than loading it directly via gym.
register(id="Continuous_MountainCar", entry_point="Mountain_Car_Custom:NewReward", max_episode_steps=max_episode_steps)


# Create the vectorized environment and PPO model
vec_env = make_vec_env(env_name, n_envs=num_envs)


policy_kwargs = dict(net_arch=[64, 64,32])  # modify hidden layers here
model = PPO("MlpPolicy", vec_env, policy_kwargs=policy_kwargs, verbose=1)

#model = PPO("MlpPolicy", vec_env, verbose=1)


print("\n=== FULL POLICY NETWORK STRUCTURE ===")
print(model.policy)  # This prints the entire architecture (extractor + heads)

print("\n=== FEATURE EXTRACTOR (mlp_extractor) ===")
print(model.policy.mlp_extractor)  # Just the policy/value feature nets

print("\n=== POLICY HEAD (actor) ===")
print(model.policy.action_net)  # Final layer mapping features → actions

print("\n=== VALUE HEAD (value_net) ===")
print(model.policy.value_net)   # Final layer mapping features → state value

print("\n=== NUMBER OF TRAINABLE PARAMETERS ===")
total_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
print(f"Total trainable parameters: {total_params}")




# Training loop below
print(f"Starting training for {num_training_episodes} episodes")
print(f"Videos saved to: mountaincar-training-videos/")

total_episodes = 0
all_episode_info = []

while total_episodes < num_training_episodes:
    model.learn(total_timesteps=timesteps_per_update)

    new_episodes = list(model.ep_info_buffer)  # creates a list of the episode info from recent episodes
    model.ep_info_buffer.clear()  #clear the buffer so we dont reuse old episodes the next time

    for info in new_episodes:
        total_episodes += 1
        all_episode_info.append({
            "episode": total_episodes,
            "reward": info["r"],
            "length": info["l"],
            "time": info["t"]
        })

        # Save a checkpoint every training period of real episodes
        if total_episodes % training_period == 0:
            checkpoint_path = os.path.join("checkpoints", f"ppo_checkpoint_{total_episodes}")
            model.save(checkpoint_path)
            print(f"Checkpoint saved at: {checkpoint_path}")


# Saves all episode info to CSV in "episode_logs" folder
os.makedirs("episode_logs", exist_ok=True)  # Ensure folder exists

df = pd.DataFrame(all_episode_info)
csv_path = os.path.join("episode_logs", "training_episode_info.csv")
df.to_csv(csv_path, index=False)

print(f"Episode info saved to: {csv_path}")


# Save the final model after training termination
model.save("checkpoints/ppo_final")
print("Final model saved.")


for episode_num in range(training_period, num_training_episodes + 1, training_period):
    checkpoint_path = os.path.join("checkpoints", f"ppo_checkpoint_{episode_num}")
    
    # Reload an existing model checkpoint
    model = PPO.load(checkpoint_path)
    
    # Setup the video recorder
    env = gym.make(env_name, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder="mountaincar-training-videos",
        name_prefix=f"training_{episode_num}",
        episode_trigger=lambda x: True #this is a recording trigger, but we simply set it to return true
    )

    # Start a new episode and record the video
    obs, info = env.reset()
    episode_over = False
    total_episode_reward = 0
    while not episode_over:
        action, _states = model.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_episode_reward += reward
        episode_over = terminated or truncated

    print(f"Video recorded for checkpoint {episode_num} with total reward: {total_episode_reward}")

    # Close the environment after recording
    env.close()


os.makedirs("plots", exist_ok=True)  # Make sure folder exist

# Plot Reward per Episode
plt.figure(figsize=(10, 5))
plt.plot(df["episode"], df["reward"], label="Episode Reward", color="blue")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Reward per Episode")
plt.grid(True)
plt.savefig("plots/reward_curve.png")
plt.show()

# Plot Episode Length
plt.figure(figsize=(10, 5))
plt.plot(df["episode"], df["length"], label="Episode Length", color="green")
plt.xlabel("Episode")
plt.ylabel("Episode Length (timesteps)")
plt.title("Episode Length per Episode")
plt.grid(True)
plt.savefig("plots/length_curve.png")
plt.show()

print("Plots saved to: episode_logs/reward_curve.png and length_curve.png")
