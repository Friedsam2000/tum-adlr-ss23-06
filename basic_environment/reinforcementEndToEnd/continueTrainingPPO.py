import numpy as np
from CustomFeatureExtractor import CustomFeatureExtractor
import sys
import os
import torch
import time
from google.cloud import storage
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from environments.GridEnvironment import GridEnvironment

sys.path.append("..")

def make_env(rank):
    def _init():
        env = GridEnvironment()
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

    num_cpu = 6  # Number of processes to use

    env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])
    env = VecMonitor(env)

    if not os.path.exists("logs"):
        os.makedirs("logs")
    if not os.path.exists("models"):
        os.makedirs("models")

    # Specify the model to continue from
    continuation_model_name = "PPO_45_0"

    logs_folders = os.listdir("logs")
    model_continued_log_dir = f"{continuation_model_name}_continued"

    policy_kwargs = dict(features_extractor_class=CustomFeatureExtractor, activation_fn=torch.nn.GELU)

    # Load the most recent model from the specified directory
    model = PPO.load(f"models/{continuation_model_name}/latest_model.zip", env=env,
                     policy_kwargs=policy_kwargs, verbose=1, tensorboard_log=f"logs/{model_continued_log_dir}", device=device)

    best_reward = -np.inf
    TIMESTEPS_PER_SAVE = 50000
    MAX_TIMESTEPS = 100000000

    while model.num_timesteps < MAX_TIMESTEPS:
        model.learn(total_timesteps=TIMESTEPS_PER_SAVE, reset_num_timesteps=False, tb_log_name=model_continued_log_dir)
        reward_mean = np.mean([ep['r'] for ep in list(model.ep_info_buffer)[-100:]])

        if reward_mean > best_reward:
            best_reward = reward_mean
            print(f"Saving model with new best reward mean {reward_mean}")
            model_path = f"models/{model_continued_log_dir}/{model.num_timesteps}.zip"
            model.save(model_path)

            blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/models/{model_continued_log_dir}/{model.num_timesteps}.zip")
            upload_to_gcs(blob, model_path)

            # Optionally delete the model locally
            os.remove(model_path)

        # Update and upload logs
        logs = os.listdir(f"logs/{model_continued_log_dir}")
        logs.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))
        latest_log = logs[-1]
        blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/logs/{model_continued_log_dir}/{latest_log}")
        upload_to_gcs(blob, f"logs/{model_continued_log_dir}/{latest_log}")
