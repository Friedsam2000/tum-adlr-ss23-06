import numpy as np
from CustomFeatureExtractor import CustomFeatureExtractor
import sys
import os
import shutil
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
            time.sleep(5)
    raise Exception(f"All retries failed for uploading {filename}.")

def download_from_gcs(blob, destination_file, max_retries=5, timeout=300):
    attempt = 0
    while attempt < max_retries:
        try:
            blob.download_to_filename(destination_file)
            print(f"Downloaded {destination_file} from GCS successfully.")
            return
        except Exception as e:
            attempt += 1
            print(f"Attempt {attempt} failed with error: {str(e)}")
            time.sleep(5)
    raise Exception(f"All retries failed for downloading {destination_file}.")

def get_latest_model_file(bucket, model_directory):
    blobs = bucket.list_blobs(prefix=model_directory)
    model_files = [blob.name for blob in blobs if blob.name.endswith('.zip')]
    if not model_files:
        raise ValueError("No model files found in the specified directory.")
    latest_model = sorted(model_files, key=lambda x: int(x.split('/')[-1].split('.')[0]))[-1]
    return latest_model

if __name__ == "__main__":
    print("GPU is available: ", torch.cuda.is_available())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bucket_name = 'test_bucket_samuelzeitler2000'
    model_name = 'PPO_45_0'
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    model_directory = f"basic_environment/reinforcementEndToEnd/models/{model_name}"

    remote_filename = get_latest_model_file(bucket, model_directory)
    local_filename = remote_filename.split("/")[-1]
    model_blob = bucket.blob(remote_filename)

    model_dir = f"models/{model_name}"
    os.makedirs(model_dir, exist_ok=True)

    download_from_gcs(model_blob, f"{model_dir}/{local_filename}")

    num_cpu = 6
    env = SubprocVecEnv([make_env(i) for i in range(num_cpu)])
    env = VecMonitor(env)

    log_dir = f"logs/{model_name}"
    old_log_dir = f"{log_dir}_old"
    if os.path.exists(log_dir):
        os.rename(log_dir, old_log_dir)
    os.makedirs(log_dir, exist_ok=True)

    # Copy old log files to the new directory
    if os.path.exists(old_log_dir):
        for file_name in os.listdir(old_log_dir):
            shutil.copy2(os.path.join(old_log_dir, file_name), log_dir)
        shutil.rmtree(old_log_dir)  # Remove the old directory after copying

    policy_kwargs = dict(features_extractor_class=CustomFeatureExtractor, activation_fn=torch.nn.GELU)
    model = PPO.load(f"{model_dir}/{local_filename}", env=env, policy_kwargs=policy_kwargs, tensorboard_log=log_dir, device=device)

    TIMESTEPS_PER_SAVE = 50000
    MAX_TIMESTEPS = 100000000
    best_reward = -np.inf

    while model.num_timesteps < MAX_TIMESTEPS:
        model.learn(total_timesteps=TIMESTEPS_PER_SAVE, reset_num_timesteps=False, tb_log_name="")
        reward_mean = np.mean([ep['r'] for ep in list(model.ep_info_buffer)[-100:]])

        if reward_mean > best_reward:
            best_reward = reward_mean
            print(f"Saving model with new best reward mean {reward_mean}")
            model.save(f"{model_dir}/{model.num_timesteps}")
            model_path = f"{model_dir}/{model.num_timesteps}.zip"

            blob = bucket.blob(f"{model_directory}/{model.num_timesteps}.zip")
            upload_to_gcs(blob, model_path)

            os.remove(model_path)  # Optionally delete the model locally after upload

        # Update log uploads to be consistent
        latest_log = next(os.walk(log_dir))[2][0]  # Assumes there's at least one log file
        blob = bucket.blob(f"basic_environment/reinforcementEndToEnd/logs/{model_name}/{latest_log}")
        upload_to_gcs(blob, f"{log_dir}/{latest_log}")
