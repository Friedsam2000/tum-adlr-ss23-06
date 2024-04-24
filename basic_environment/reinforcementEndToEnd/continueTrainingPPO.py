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
import subprocess

sys.path.append("..")

def make_env(rank):
    def _init():
        env = GridEnvironment()
        return env
    return _init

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


def get_latest_model_file(bucket, model_directory):
    """ Fetch the latest model file based on the highest timestep from the bucket directory. """
    blobs = bucket.list_blobs(prefix=model_directory)
    model_files = [blob.name for blob in blobs if blob.name.endswith('.zip')]
    if not model_files:
        raise ValueError("No model files found in the specified directory.")
    latest_model = sorted(model_files, key=lambda x: int(x.split('/')[-1].split('.')[0]))[-1]
    return latest_model

if __name__ == "__main__":
    # Set up
    print("GPU is available: ", torch.cuda.is_available())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bucket_name = 'test_bucket_samuelzeitler2000'
    model_name = 'PPO_45_0'
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    model_directory = f"basic_environment/reinforcementEndToEnd/models/{model_name}"

    # Get the latest model file
    try:
        remote_filename = get_latest_model_file(bucket, model_directory)
        local_filename = remote_filename.split("/")[-1]
        model_blob = bucket.blob(remote_filename)

        # Download model
        model_dir = f"models/{model_name}"
        os.makedirs(model_dir, exist_ok=True)
        download_from_gcs(model_blob, f"{model_dir}/{local_filename}")
        print(f"Model downloaded: {local_filename}")

    except Exception as e:
        print(f"Error: {e}")
