import argparse
from collections import Counter, defaultdict
import logging
import os
from pathlib import Path
import sys
import time
import requests
import json


# Set headless backend before importing cv2 to avoid Qt display issues
# Disable all GUI backends and Qt entirely
os.environ['MPLBACKEND'] = 'Agg'
os.environ['QT_QPA_PLATFORM'] = 'xcb'  # Use X11 backend which is available
os.environ['DISPLAY'] = ''  # But don't actually connect to display
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
os.environ['OPENCV_VIDEOIO_PRIORITY_INTEL_MFX'] = '0'


# Set JAX flags to avoid compilation cache issues
os.environ['XLA_FLAGS'] = '--xla_gpu_enable_triton_softmax_fusion=false --xla_gpu_triton_gemm_any=false'
os.environ['JAX_COMPILATION_CACHE_DIR'] = '/tmp/jax_cache'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.8'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'


# Don't import cv2 at all to avoid Qt issues
# import cv2
from tqdm import tqdm


# Monkey patch for numpy compatibility with older dependencies
import numpy as np
if not hasattr(np, 'int'):
   np.int = np.int64
if not hasattr(np, 'float'):
   np.float = np.float64
if not hasattr(np, 'bool'):
   np.bool = np.bool_


import jax_diffusion_model  # For subgoal generation
import lc_diffusion_policy




# This is for using the locally installed repo clone when using slurm
from calvin_agent.models.calvin_base_model import CalvinBaseModel


sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())


from calvin_agent.evaluation.ood_sequences import get_ood_sequences, get_ood_task_to_instructions
from calvin_agent.evaluation.utils import (
   get_default_model_and_env,
   get_env_state_for_initial_condition,
)
from calvin_agent.utils.utils import get_all_checkpoints, get_checkpoints_for_epochs, get_last_checkpoint
import hydra
import numpy as np
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from termcolor import colored
import torch
from tqdm.auto import tqdm
from PIL import Image


from calvin_env.envs.play_table_env import get_env


logger = logging.getLogger(__name__)


EP_LEN = 360


susie_model = jax_diffusion_model.DiffusionModel()
log_dir = "diffusion_model_results"


def safe_create_video(image_list, output_path, size=(200, 200), fps=15, image_frames=False):
   """Create video using imageio to avoid Qt issues in headless environments."""
   try:
       import imageio
      
       # Ensure size is divisible by 16 for video compatibility
       adjusted_size = (
           ((size[0] + 15) // 16) * 16,  # Round up to nearest multiple of 16
           ((size[1] + 15) // 16) * 16
       )
      
       if image_frames:
           img_dir = output_path.replace('.mp4', '_frames')
           os.makedirs(img_dir, exist_ok=True)
       # Prepare images for video creation
       processed_images = []
       for i, img in enumerate(image_list):
           # Convert numpy array to PIL Image for resizing
           pil_img = Image.fromarray(img.astype(np.uint8))
           # Resize to video-compatible size
           pil_img = pil_img.resize(adjusted_size, Image.LANCZOS)
          
           # Convert back to numpy array
           processed_img = np.array(pil_img)
           processed_images.append(processed_img)
          


           if image_frames:
               img_path = os.path.join(img_dir, f"frame_{i:04d}.png")
               original_pil = Image.fromarray(img.astype(np.uint8))
               if original_pil.size != size:
                   original_pil = original_pil.resize(size, Image.LANCZOS)
               original_pil.save(img_path)
      
       # Create video using imageio
       try:
           with imageio.get_writer(output_path, fps=fps, codec='libx264', pixelformat='yuv420p') as writer:
               for img in processed_images:
                   writer.append_data(img)
          
           return True
          
       except Exception as video_error:
           print(f"Video creation failed ({video_error}), but frames saved to {img_dir}")
           return True  # Still return True since we have the frames
      
   except ImportError:
       print("imageio not available, saving frames only...")
       # Fallback to frame-only saving
       img_dir = output_path.replace('.mp4', '_frames')
       os.makedirs(img_dir, exist_ok=True)
      
       for i, img in enumerate(image_list):
           img_path = os.path.join(img_dir, f"frame_{i:04d}.png")
           pil_img = Image.fromarray(img.astype(np.uint8))
           if pil_img.size != size:
               pil_img = pil_img.resize(size, Image.LANCZOS)
           pil_img.save(img_path)
      
       return True
      
   except Exception as e:
       print(f"Error in safe_create_video {output_path}: {e}")
       return False


def make_env(dataset_path):
   val_folder = Path(dataset_path) / "validation"
   env = get_env(val_folder, show_gui=False)


   # insert your own env wrapper
   # env = Wrapper(env)
   return env




def recur_goal_images(model, obs, language_task, num=10):
   goal_image = obs["rgb_obs"]["rgb_static"]
   goal_image_list = [goal_image]
   for _ in range(num):
       goal_image = model.generate(language_task, goal_image)
       goal_image_list.append(goal_image)
   return goal_image_list


def evaluate_policy(model, env):
   """
   Run this function to evaluate a Diffusion model in recursion on OOD sequences.


   Args:
       model: Must implement methods of CalvinBaseModel.
       env: (Wrapped) calvin env.


   Returns:
       Dictionary with results
   """


   ood_sequences = get_ood_sequences() # list of (state, task_name), tasks from ood_playtable_validation.yaml


   ood_sequences = tqdm(ood_sequences, position=0, leave=True)
   task_to_instructions = get_ood_task_to_instructions()
   episode_num = [0]
   for initial_state, task_name in ood_sequences:
       evaluate_task(env, model, initial_state, task_name, task_to_instructions, episode_num)
   return


def evaluate_task(env, model, initial_state, task_name, task_to_instructions, episode_num):
   for instruction in task_to_instructions[task_name]:
       robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
       env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
       obs = env.get_obs()
       goal_images_list = recur_goal_images(model, obs, instruction, num=10)
       episode_log_dir = os.path.join(log_dir, "ep" + str(episode_num[0]))
       if not os.path.exists(episode_log_dir):
           os.makedirs(episode_log_dir)
       safe_create_video(
               goal_images_list,
               os.path.join(episode_log_dir, "recurrent_goals.mp4"),
               size=(200, 200),
               fps=1,
               image_frames=True
           )
       with open(os.path.join(episode_log_dir, "recurrent_goal_language_task.txt"), "w") as f:
           f.write(instruction)
       episode_num[0] += 1
   return
  




def main():
   seed_everything(0, workers=True)  # type:ignore
   parser = argparse.ArgumentParser(description="Evaluate a language-conditioned trained model on multistep sequences with language goals.")
   parser.add_argument("--dataset_path", type=str, help="Path to the dataset root directory.")


   # arguments for loading default model
   parser.add_argument(
       "--train_folder", type=str, help="If calvin_agent was used to train, specify path to the log dir."
   )
   parser.add_argument(
       "--checkpoints",
       type=str,
       default=None,
       help="Comma separated list of epochs for which checkpoints will be loaded",
   )
   parser.add_argument(
       "--checkpoint",
       type=str,
       default=None,
       help="Path of the checkpoint",
   )
   parser.add_argument(
       "--last_k_checkpoints",
       type=int,
       help="Specify the number of checkpoints you want to evaluate (starting from last). Only used for calvin_agent.",
   )


   # arguments for loading custom model or custom language embeddings
   parser.add_argument(
       "--custom_model", action="store_true", help="Use this option to evaluate a custom model architecture."
   )


   parser.add_argument("--debug", action="store_true", help="Print debug info and visualize environment.")


   parser.add_argument("--eval_log_dir", default=None, type=str, help="Where to log the evaluation results.")


   parser.add_argument("--device", default=0, type=int, help="CUDA device")
   args = parser.parse_args()


   # evaluate a custom model
   if args.custom_model:
       env = make_env(args.dataset_path)
       evaluate_policy(susie_model, env)
   else:
       assert "train_folder" in args


       checkpoints = []
       if args.checkpoints is None and args.last_k_checkpoints is None and args.checkpoint is None:
           print("Evaluating model with last checkpoint.")
           checkpoints = [get_last_checkpoint(Path(args.train_folder))]
       elif args.checkpoints is not None:
           print(f"Evaluating model with checkpoints {args.checkpoints}.")
           checkpoints = get_checkpoints_for_epochs(Path(args.train_folder), args.checkpoints)
       elif args.checkpoints is None and args.last_k_checkpoints is not None:
           print(f"Evaluating model with last {args.last_k_checkpoints} checkpoints.")
           checkpoints = get_all_checkpoints(Path(args.train_folder))[-args.last_k_checkpoints :]
       elif args.checkpoint is not None:
           checkpoints = [Path(args.checkpoint)]


       env = None
       for checkpoint in checkpoints:
           epoch = checkpoint.stem.split("=")[1]
           model, env, _ = get_default_model_and_env(
               args.train_folder,
               args.dataset_path,
               checkpoint,
               env=env,
               device_id=args.device,
           )
           evaluate_policy(model, env)




if __name__ == "__main__":
   main()

