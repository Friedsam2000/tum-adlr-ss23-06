import numpy as np
import os
import sys
import time
import torch
from google.cloud import storage
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from environments.GridEnvironment import GridEnvironment
from CustomFeatureExtractor import CustomFeatureExtractor

sys.path.append("..")

def make_env(rank, logs_dir):
    def _init():
        env = GridEnvironment(num_obstacles=9)
        # Create a unique log directory for each environment
        env_log_dir = os.path.join(logs_dir, f"env_{rank}")
        ensure_directory(env_log_dir)
        env = Monitor(env, env_log_dir)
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
            print(f"Attempt {attempt+1} failed with error: {str(e)}")
            attempt += 1
            time.sleep(5)  # Wait for 5 seconds before retrying
    raise Exception(f"All retries failed for uploading {filename}.")

def ensure_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_latest_log(logs_dir):
    try:
        logs = sorted([f for f in os.listdir(logs_dir) if "tfevents" in f], key=lambda x: os.path.getmtime(os.path.join(logs_dir, x)))
        if logs:
            print(f"Latest log to upload: {logs[-1]}")
            return logs[-1]
        else:
            print(f"No logs to upload from {logs_dir}.")
            return None
    except Exception as e:
        print(f"Error accessing logs from {logs_dir}: {e}")
        return None

if __name__ == "__main__":
    print("GPU is available: ", torch.cuda.is_available())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bucket_name = 'test_bucket_samuelzeitler2000'
    storage_client = storage.Client()
    bucket = storage_client.get_bucket(bucket_name)
    num_cpu = 8

    ensure_directory("logs")
    ensure_directory("models")

    logs_folders = os.listdir("logs")
    logs_dir = f"logs/PPO_{len(logs_folders)}_0"
    models_dir = f"models/PPO_{len(logs_folders)}_0"
    ensure_directory(logs_dir)
    ensure_directory(models_dir)

    envs = [make_env(i, logs_dir) for i in range(num_cpu)]
    env = SubprocVecEnv(envs)
    env = VecMonitor(env, filename=os.path.join(logs_dir, "monitor.csv"))

    policy_kwargs = dict(features_extractor_class=CustomFeatureExtractor)
    model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, verbose=1)

    best_reward = -np.inf
    TIMESTEPS_PER_SAVE = 30000
    MAX_TIMESTEPS = 100000000

    while model.num_timesteps < MAX_TIMESTEPS:
        model.learn(total_timesteps=TIMESTEPS_PER_SAVE, reset_num_timesteps=False,
                    tb_log_name=f"PPO_{len(logs_folders)}")
        reward_mean = np.mean([ep['r'] for ep in list(model.ep_info_buffer)[-100:]])

        if reward_mean > best_reward:
            best_reward = reward_mean
            print(f"Saving model with new best reward mean {reward_mean}")
            model_path = f"{models_dir}/{model.num_timesteps}.zip"
            model.save(model_path)
            blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/models/PPO_{len(logs_folders)}_0/{model.num_timesteps}.zip")
            upload_to_gcs(blob, model_path)
            os.remove(model_path)  # Optionally delete the model locally

        latest_log = get_latest_log(logs_dir)
        if latest_log:
            blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/logs/PPO_{len(logs_folders)}_0/{latest_log}")
            upload_to_gcs(blob, os.path.join(logs_dir, latest_log))
