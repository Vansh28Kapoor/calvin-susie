import argparse
from collections import Counter, defaultdict
import logging
import os
from pathlib import Path
import sys
import time
import requests
import json
from collections import defaultdict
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
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.85'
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
import lc_diffusion_policy_no_susie


# This is for using the locally installed repo clone when using slurm
from calvin_agent.models.calvin_base_model import CalvinBaseModel

sys.path.insert(0, Path(__file__).absolute().parents[2].as_posix())

from calvin_agent.evaluation.ood_sequences import get_ood_sequences, get_ood_task_to_instructions
from calvin_agent.evaluation.utils import (
    collect_plan,
    count_success,
    create_tsne,
    get_default_model_and_env,
    get_env_state_for_initial_condition,
    get_log_dir,
    join_vis_lang,
    print_and_save,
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
import yaml
from calvin_env.envs.play_table_env import get_env

logger = logging.getLogger(__name__)

EP_LEN = 360
instructions_path = "susie_instructions"
similar_instruction_path = "new_playtable"
def get_language_tasks_from_config(instructions_path):
    config_path = Path(__file__).parent.parent.parent / "conf" / "annotations" / f"{instructions_path}.yaml" 
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        return list(config.keys())

task_list = get_language_tasks_from_config(instructions_path)
conf_dir = Path(__file__).parent.parent.parent / "conf"
# similar_instruction_list = get_ood_task_to_instructions(similar_instruction_path)
# rotate_red_block_right/rotate_red_block_left
# push_red_block_right/push_red_block_left
# move_slider_left/move_slider_right
# open_drawer/close_drawer
# lift_red_block_table/lift_red_block_slider/lift_red_block_drawer
# place_in_slider/place_in_drawer
# push_into_drawer
# stack_block/unstack_block
# turn_on_lightbulb/turn_off_lightbulb
# turn_on_led/turn_off_led

def map_task_to_similar(task_name):
    """
    Maps complex tasks to their corresponding set of instructions.
    
    Handles two types of mappings:
    1. position_{color}_block tasks → rotate_{color}_block_right, push_{color}_block_right, lift_{color}_block_table
    2. Special composite tasks:
       - place_all_in_drawer → open_drawer, close_drawer, place_in_drawer, push_into_drawer
       - blocks_on_line → push_red_block_right, lift_blue_block_table, rotate_pink_block_left
       - blue_block_above_cabinet → open_drawer, close_drawer, rotate_red_block_right
    
    Args:
        task_name: Task name to map
        
    Returns:
        List of instruction task names, or None if no mapping exists
    """
    import re
    
    # Special composite task mappings
    special_mappings = {
        "place_all_in_drawer": [
            "open_drawer",
            "close_drawer",
            "place_in_drawer",
            "push_into_drawer"
        ],
        "blocks_on_line": [
            "push_red_block_right",
            "lift_blue_block_table",
            "rotate_pink_block_left"
        ],
        "blue_block_above_cabinet": [
            "move_slider_left",
            "move_slider_right",
            "rotate_blue_block_right",
            "lift_blue_block_table"
        ]
    }
    
    # Check special mappings first
    if task_name in special_mappings:
        return special_mappings[task_name]
    
    # Match pattern: position_{color}_block_{anything}
    match = re.match(r'position_(\w+)_block_', task_name)
    
    if match:
        color = match.group(1)
        # Generate the three corresponding instructions
        instructions = [
            f"rotate_{color}_block_right",
            f"push_{color}_block_right",
            f"lift_{color}_block_table"
        ]
        return instructions
    
    # No mapping found
    return None

alternate_language_mappings = {}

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


class ZeroGoalLanguageConditionedModel(CalvinBaseModel):
    """Custom model that uses language-conditioned diffusion policy with SUSIE subgoal generation.
    
    This model:
    1. Uses diffusion model to generate visual subgoals from language instructions
    2. Concatenates subgoals with observations (matching training data format)
    3. Uses lc_ddpm_bc agent trained with load_susie_goal_images=True
    """
    
    def __init__(self):
        self.diffusion_model = jax_diffusion_model.DiffusionModel()
        self.lc_policy = lc_diffusion_policy_no_susie.LCDiffusionPolicyNoSUSIE()
        self.log_dir = "ood_experiments_lc_no_susie"
        self.episode_counter = None
        self.language_task = None
        self.task_name = None
        self.obs_image_seq = None
        self.action_seq = None
        self.combined_images = None
        self.task_to_instructions = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")

        # Other necessary variables for running rollouts
        self.goal_image = {}
        self.subgoal_counter = 0
        self.subgoal_max = 20  # Regenerate subgoal every 20 steps
        self.pbar = None

    def reset(self):
        if self.episode_counter is None: # this is the first time reset has been called
            self.episode_counter = 0
            self.obs_image_seq = []
            self.action_seq = []
            self.combined_images = defaultdict(list)
            self.goal_image = {}
        else:
            episode_log_dir = os.path.join(self.log_dir, "ep" + str(self.episode_counter))
            if not os.path.exists(episode_log_dir):
                os.makedirs(episode_log_dir)
            for i, similar_task in enumerate(map_task_to_similar(self.task_name)):
                similar_task_log_dir = os.path.join(episode_log_dir, similar_task)
                if not os.path.exists(similar_task_log_dir):
                    os.makedirs(similar_task_log_dir)
                with open(os.path.join(similar_task_log_dir, "language_task.txt"), "w") as f:
                    f.write(self.task_to_instructions[similar_task][0])
                #log combined video
                safe_create_video(
                    self.combined_images[similar_task],
                    os.path.join(similar_task_log_dir, "combined.mp4"),
                    size=(400, 200),
                    fps=10
                )
            # Log the language task
            with open(os.path.join(episode_log_dir, "language_task.txt"), "w") as f:
                f.write(self.language_task)
            
            # Log the observation video
            safe_create_video(
                self.obs_image_seq, 
                os.path.join(episode_log_dir, "trajectory.mp4"),
                size=(200, 200),
                fps=10
            )


            # # Log the actions
            # np.save(os.path.join(episode_log_dir, "actions.npy"), np.array(self.action_seq))

            # Update/reset all the variables
            self.episode_counter += 1
            self.obs_image_seq = []
            self.action_seq = []
            self.goal_image = {}
            self.combined_images = defaultdict(list)
            self.subgoal_counter = 0

            # Reset the LC policy
            self.lc_policy.reset()

        # tqdm progress bar
        if self.pbar is not None:
            self.pbar.close()
        self.pbar = tqdm(total=EP_LEN)

    def step(self, obs, goal, task_name):
        """
        Args:
            obs: environment observations
            goal: language instruction (string)
        Returns:
            action: predicted action
        """
        rgb_obs = obs["rgb_obs"]["rgb_static"]
        self.language_task = goal
        self.task_name = task_name

        # If we need to, generate a new goal image using the diffusion model
        if not self.goal_image or self.subgoal_counter >= self.subgoal_max:
            for similar_task in map_task_to_similar(task_name):   
                similar_instruction = self.task_to_instructions[similar_task][0]     
                self.goal_image[similar_task] = self.diffusion_model.generate(similar_instruction, rgb_obs)
            self.subgoal_counter = 0

        for similar_task in map_task_to_similar(task_name):   
            self.combined_images[similar_task].append(np.concatenate([rgb_obs, self.goal_image[similar_task]], axis=1))
            assert self.combined_images[similar_task][-1].shape == (200, 400, 3)

        # Log the image observation and the goal image
        self.obs_image_seq.append(rgb_obs)

        # Query the language-conditioned behavior cloning model with concatenated obs+goal
        # The policy expects the goal image concatenated with obs (matching training format)
        action_cmd = self.lc_policy.predict_action(rgb_obs, self.language_task)

        # Log the predicted action
        self.action_seq.append(action_cmd)

        # Update variables
        self.subgoal_counter += 1

        # Update progress bar
        self.pbar.update(1)

        return action_cmd

def recur_goal_images(model, obs, language_task, num=10):
    goal_image = obs["rgb_obs"]["rgb_static"]
    goal_image_list = [goal_image]
    for _ in range(num):
        goal_image = model.diffusion_model.generate(language_task, goal_image)
        goal_image_list.append(goal_image)
    return goal_image_list

def evaluate_policy(model, env):
    """
    Run this function to evaluate a model on OOD sequences.

    Args:
        model: Must implement methods of CalvinBaseModel.
        env: (Wrapped) calvin env.
        epoch:

    Returns:
        Dictionary with results
    """

    # conf_dir = Path(__file__).absolute().parents[2] / "conf"
    # task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/ood_playtable_tasks.yaml")
    # task_oracle = hydra.utils.instantiate(task_cfg)

    ood_sequences = get_ood_sequences() # list of (state, task_name), tasks from ood_playtable_validation.yaml

    results = []

    ood_sequences = tqdm(ood_sequences, position=0, leave=True)
    task_to_instructions = get_ood_task_to_instructions()

    for initial_state, task_name in ood_sequences:
        evaluate_task(env, model, None, initial_state, task_name, task_to_instructions)
        # result = evaluate_task(env, model, None, initial_state, task_name, task_to_instructions)
    #     results.append((task_name, result))
    #     ood_sequences.set_description(
    #         " ".join([f"{i} : {v * 100:.2f}% |" for i, v in results]) + "|"
    #     )
    # for task, performance in results:
    #     print(f"Task: {task} |  Performance: {performance * 100:.2f}%")

    # return results

def evaluate_task(env, model, task_oracle, initial_state, task_name, task_to_instructions):
    # success_counter = 0
    for instruction in task_to_instructions[task_name]:
        robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
        env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        # obs = env.get_obs()
        rollout(env, model, task_oracle, task_name, instruction)
        # if success:
        #     success_counter += 1
        # goal_images_list = recur_goal_images(model, obs, instruction, num=10)
        # episode_log_dir = os.path.join(model.log_dir, "ep" + str(model.episode_counter))
        # if not os.path.exists(episode_log_dir):
        #     os.makedirs(episode_log_dir)
        # safe_create_video(
        #         goal_images_list, 
        #         os.path.join(episode_log_dir, "recurrent_goals.mp4"),
        #         size=(200, 200),
        #         fps=1,
        #         image_frames=True
        #     )
        # with open(os.path.join(episode_log_dir, "recurrent_goal_language_task.txt"), "w") as f:
        #     f.write(instruction)
    # return success_counter/len(task_to_instructions[task_name])
    
def rollout(env, model, task_oracle, task_name, instruction):
    obs = env.get_obs()
    model.reset()
    start_info = env.get_info()

    for step in range(EP_LEN):
        action = model.step(obs, instruction, task_name)
        obs, _, _, current_info = env.step(action)

        # # check if current step solves a task
        # current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {task_name})
        # if len(current_task_info) > 0:
        #     return True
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
        model = ZeroGoalLanguageConditionedModel()
        env = make_env(args.dataset_path)
        evaluate_policy(model, env)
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