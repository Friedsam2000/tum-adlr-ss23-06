import numpy as np
from CustomFeatureExtractor import CustomFeatureExtractor
import sys
sys.path.append("..")
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from environments.GridEnvironment import GridEnvironment
import os
from google.cloud import storage
from stable_baselines3 import PPO
import torch
import time

def make_env(rank):
    def _init():
        env = GridEnvironment(num_obstacles=9)
        return env
    return _init

def upload_to_gcs(blob, filename, max_retries=5, timeout=300):
    attempt = 0
    while attempt < max_retries:
        try:
            blob.upload_from_filename(filename=filename, timeout=timeout)
            print(f"Uploaded {filename} to GCS successfully.")
            return
        except Exception as e:
            attempt += 1
            print(f"Attempt {attempt} failed with error: {str(e)}")
            time.sleep(5)  # Wait for 5 seconds before retrying
    raise Exception(f"All retries failed for uploading {filename}.")

if __name__ == "__main__":

    # Set up the GPU or use the CPU
    print("GPU is available: ", torch.cuda.is_available())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Set up the bucket (google cloud storage)
    bucket_name = 'test_bucket_samuelzeitler2000'
    storage_client = storage.Client()
    bucket = storage_client.get_bucket(bucket_name)

    num_cpu = 4  # Number of processes to use

    env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])
    env = VecMonitor(env)

    if not os.path.exists("logs"):
        os.makedirs("logs")
    if not os.path.exists("models"):
        os.makedirs("models")

    logs_folders = os.listdir("logs")
    policy_kwargs = dict(features_extractor_class=CustomFeatureExtractor)

    model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log="logs",
                device=device, learning_rate=2e-4, n_steps=2048, batch_size=64, n_epochs=15,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                max_grad_norm=0.5, use_sde=False, sde_sample_freq=-1, target_kl=None)

    if not os.path.exists(f"models/PPO_{len(logs_folders)}_0"):
        os.makedirs(f"models/PPO_{len(logs_folders)}_0")

    best_reward = -np.inf
    TIMESTEPS_PER_SAVE = 16384
    MAX_TIMESTEPS = 100000000

    while model.num_timesteps < MAX_TIMESTEPS:
        model.learn(total_timesteps=TIMESTEPS_PER_SAVE, reset_num_timesteps=False, tb_log_name=f"PPO_{len(logs_folders)}")
        reward_mean = np.mean([ep['r'] for ep in list(model.ep_info_buffer)[-100:]])

        if reward_mean > best_reward:
            best_reward = reward_mean
            print(f"Saving model with new best reward mean {reward_mean}")
            model.save(f"models/PPO_{len(logs_folders)}_0/{model.num_timesteps}")
            model_path = f"models/PPO_{len(logs_folders)}_0/{model.num_timesteps}.zip"

            blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/models/PPO_{len(logs_folders)}_0/{model.num_timesteps}.zip")
            upload_to_gcs(blob, model_path)

            # Optionally delete the model locally
            os.remove(model_path)

        logs = os.listdir(f"logs/PPO_{len(logs_folders)}_0")
        logs.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))
        latest_log = logs[-1]
        blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/logs/PPO_{len(logs_folders)}_0/{latest_log}")
        upload_to_gcs(blob, f"logs/PPO_{len(logs_folders)}_0/{latest_log}")
