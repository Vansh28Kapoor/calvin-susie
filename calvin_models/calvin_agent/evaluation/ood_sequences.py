from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import functools
from itertools import product
import logging
import multiprocessing
from operator import add
import yaml
from pathlib import Path

from calvin_agent.evaluation.utils import temp_seed
import numpy as np

logger = logging.getLogger(__name__)

instructions_path = "susie_instructions"
# OOD task categories - more granular than standard tasks
ood_task_categories = {
    # Standard rotations (60 degrees)
    "rotate_red_block_right": 1,
    "rotate_red_block_left": 1,
    "rotate_blue_block_right": 1,
    "rotate_blue_block_left": 1,
    "rotate_pink_block_right": 1,
    "rotate_pink_block_left": 1,
    
    # Standard pushing
    "push_red_block_right": 2,
    "push_red_block_left": 2,
    "push_blue_block_right": 2,
    "push_blue_block_left": 2,
    "push_pink_block_right": 2,
    "push_pink_block_left": 2,
    
    # Standard drawer/slider
    "move_slider_left": 3,
    "move_slider_right": 3,
    "open_drawer": 4,
    "close_drawer": 4,
    
    # Standard lifting
    "lift_red_block_table": 5,
    "lift_red_block_slider": 6,
    "lift_red_block_drawer": 7,
    "lift_blue_block_table": 5,
    "lift_blue_block_slider": 6,
    "lift_blue_block_drawer": 7,
    "lift_pink_block_table": 5,
    "lift_pink_block_slider": 6,
    "lift_pink_block_drawer": 7,
    
    # Standard placing
    "place_in_slider": 8,
    "place_in_drawer": 8,
    
    # Standard stacking
    "stack_block": 9,
    "unstack_block": 10,
    
    # Standard lights
    "turn_on_lightbulb": 11,
    "turn_off_lightbulb": 11,
    "turn_on_led": 11,
    "turn_off_led": 11,
    
    # Standard push into drawer
    "push_into_drawer": 12,
    
    # OOD ROTATION TASKS - SPECIFIC DEGREES
    # 45 degree rotations
    "rotate_red_block_45_clockwise": 13,
    "rotate_red_block_45_counterclockwise": 13,
    "rotate_blue_block_45_clockwise": 13,
    "rotate_blue_block_45_counterclockwise": 13,
    "rotate_pink_block_45_clockwise": 13,
    "rotate_pink_block_45_counterclockwise": 13,
    
    # 90 degree rotations
    "rotate_red_block_90_clockwise": 14,
    "rotate_red_block_90_counterclockwise": 14,
    "rotate_blue_block_90_clockwise": 14,
    "rotate_blue_block_90_counterclockwise": 14,
    "rotate_pink_block_90_clockwise": 14,
    "rotate_pink_block_90_counterclockwise": 14,
    
    # 180 degree rotations
    "rotate_red_block_180": 15,
    "rotate_red_block_180_clockwise": 15,
    "rotate_red_block_180_counterclockwise": 15,
    "rotate_blue_block_180": 15,
    "rotate_blue_block_180_clockwise": 15,
    "rotate_blue_block_180_counterclockwise": 15,
    "rotate_pink_block_180": 15,
    "rotate_pink_block_180_clockwise": 15,
    "rotate_pink_block_180_counterclockwise": 15,
    
    # 270 degree rotations
    "rotate_red_block_270_clockwise": 16,
    "rotate_red_block_270_counterclockwise": 16,
    "rotate_blue_block_270_clockwise": 16,
    "rotate_blue_block_270_counterclockwise": 16,
    "rotate_pink_block_270_clockwise": 16,
    "rotate_pink_block_270_counterclockwise": 16,
    
    # Partial rotations
    "rotate_red_block_halfway": 17,
    "rotate_red_block_halfway_left": 17,
    "rotate_red_block_halfway_right": 17,
    "rotate_blue_block_halfway": 17,
    "rotate_blue_block_halfway_left": 17,
    "rotate_blue_block_halfway_right": 17,
    "rotate_pink_block_halfway": 17,
    "rotate_pink_block_halfway_left": 17,
    "rotate_pink_block_halfway_right": 17,
    
    "rotate_red_block_quarter": 18,
    "rotate_red_block_quarter_left": 18,
    "rotate_red_block_quarter_right": 18,
    "rotate_blue_block_quarter": 18,
    "rotate_blue_block_quarter_left": 18,
    "rotate_blue_block_quarter_right": 18,
    "rotate_pink_block_quarter": 18,
    "rotate_pink_block_quarter_left": 18,
    "rotate_pink_block_quarter_right": 18,
    
    "rotate_red_block_three_quarters": 19,
    "rotate_red_block_three_quarters_left": 19,
    "rotate_red_block_three_quarters_right": 19,
    "rotate_blue_block_three_quarters": 19,
    "rotate_blue_block_three_quarters_left": 19,
    "rotate_blue_block_three_quarters_right": 19,
    "rotate_pink_block_three_quarters": 19,
    "rotate_pink_block_three_quarters_left": 19,
    "rotate_pink_block_three_quarters_right": 19,
    
    # OOD DRAWER TASKS
    "open_drawer_slightly": 20,
    "open_drawer_halfway": 20,
    "open_drawer_three_quarters": 20,
    "close_drawer_slightly": 21,
    "close_drawer_halfway": 21,
    "close_drawer_almost_completely": 21,
    
    # OOD SLIDER TASKS
    "slide_door_halfway_left": 22,
    "slide_door_quarter_left": 22,
    "slide_door_three_quarters_left": 22,
    "slide_door_slightly_left": 22,
    "slide_door_slightly_right": 22,
    "slide_door_to_middle": 22,
    
    # OOD SPATIAL POSITIONING TASKS
    "position_red_block_center": 23,
    "position_blue_block_center": 23,
    "position_pink_block_center": 23,
    
    "position_red_block_top_left": 24,
    "position_red_block_top_right": 24,
    "position_red_block_bottom_left": 24,
    "position_red_block_bottom_right": 24,
    "position_blue_block_top_left": 24,
    "position_blue_block_top_right": 24,
    "position_blue_block_bottom_left": 24,
    "position_blue_block_bottom_right": 24,
    "position_pink_block_top_left": 24,
    "position_pink_block_top_right": 24,
    "position_pink_block_bottom_left": 24,
    "position_pink_block_bottom_right": 24,
    
    "position_red_block_left_edge": 25,
    "position_red_block_right_edge": 25,
    "position_blue_block_left_edge": 25,
    "position_blue_block_right_edge": 25,
    "position_pink_block_left_edge": 25,
    "position_pink_block_right_edge": 25,
    
    "position_red_block_far_left": 26,
    "position_red_block_far_right": 26,
    "position_blue_block_far_left": 26,
    "position_blue_block_far_right": 26,
    "position_pink_block_far_left": 26,
    "position_pink_block_far_right": 26,
    
    "position_red_block_left_side": 27,
    "position_red_block_right_side": 27,
    "position_blue_block_left_side": 27,
    "position_blue_block_right_side": 27,
    "position_pink_block_left_side": 27,
    "position_pink_block_right_side": 27,
    
    # OOD CONTAINER PLACEMENT TASKS
    "place_red_block_drawer_front": 28,
    "place_red_block_drawer_back": 28,
    "place_red_block_drawer_center": 28,
    "place_red_block_drawer_left": 28,
    "place_red_block_drawer_right": 28,
    "place_blue_block_drawer_front": 28,
    "place_blue_block_drawer_back": 28,
    "place_blue_block_drawer_center": 28,
    "place_pink_block_drawer_front": 28,
    "place_pink_block_drawer_back": 28,
    "place_pink_block_drawer_center": 28,
    
    "place_red_block_slider_left": 29,
    "place_red_block_slider_right": 29,
    "place_red_block_slider_center": 29,
    "place_blue_block_slider_left": 29,
    "place_blue_block_slider_right": 29,
    "place_blue_block_slider_center": 29,
    "place_pink_block_slider_left": 29,
    "place_pink_block_slider_right": 29,
    "place_pink_block_slider_center": 29,
}


# OOD tasks with conditions and effects (simplified for single-step evaluation)
ood_tasks = {
    # All block rotation tasks (table-based, no preconditions needed)
    "rotate_red_block_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    # All OOD rotation tasks (45, 90, 180, 270 degrees and partial)
    "rotate_red_block_45_clockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_45_counterclockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_45_clockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_45_counterclockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_45_clockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_45_counterclockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "rotate_red_block_90_clockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_90_counterclockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_90_clockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_90_counterclockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_90_clockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_90_counterclockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "rotate_red_block_180": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_180_clockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_180_counterclockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_180": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_180_clockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_180_counterclockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_180": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_180_clockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_180_counterclockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "rotate_red_block_270_clockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_270_counterclockwise": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_270_clockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_270_counterclockwise": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_270_clockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_270_counterclockwise": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    # Partial rotations
    "rotate_red_block_halfway": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_halfway_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_halfway_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_halfway": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_halfway_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_halfway_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_halfway": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_halfway_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_halfway_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "rotate_red_block_quarter": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_quarter_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_quarter_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_quarter": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_quarter_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_quarter_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_quarter": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_quarter_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_quarter_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "rotate_red_block_three_quarters": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_three_quarters_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_red_block_three_quarters_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "rotate_blue_block_three_quarters": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_three_quarters_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_blue_block_three_quarters_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "rotate_pink_block_three_quarters": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_three_quarters_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "rotate_pink_block_three_quarters_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    # Standard tasks
    "push_red_block_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "push_red_block_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "push_blue_block_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "push_blue_block_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "push_pink_block_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "push_pink_block_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "move_slider_left": [{"condition": {"slider": "right", "grasped": 0}, "effect": {"slider": "left"}}],
    "move_slider_right": [{"condition": {"slider": "left", "grasped": 0}, "effect": {"slider": "right"}}],
    "open_drawer": [{"condition": {"drawer": "closed", "grasped": 0}, "effect": {"drawer": "open"}}],
    "close_drawer": [{"condition": {"drawer": "open", "grasped": 0}, "effect": {"drawer": "closed"}}],
    
    # OOD drawer tasks
    "open_drawer_slightly": [{"condition": {"drawer": "closed", "grasped": 0}, "effect": {"drawer": "open"}}],
    "open_drawer_halfway": [{"condition": {"drawer": "closed", "grasped": 0}, "effect": {"drawer": "open"}}],
    "open_drawer_three_quarters": [{"condition": {"drawer": "closed", "grasped": 0}, "effect": {"drawer": "open"}}],
    "close_drawer_slightly": [{"condition": {"drawer": "open", "grasped": 0}, "effect": {"drawer": "closed"}}],
    "close_drawer_halfway": [{"condition": {"drawer": "open", "grasped": 0}, "effect": {"drawer": "closed"}}],
    "close_drawer_almost_completely": [{"condition": {"drawer": "open", "grasped": 0}, "effect": {"drawer": "closed"}}],
    
    # OOD slider tasks
    "slide_door_halfway_left": [{"condition": {"slider": "right", "grasped": 0}, "effect": {"slider": "left"}}],
    "slide_door_quarter_left": [{"condition": {"slider": "right", "grasped": 0}, "effect": {"slider": "left"}}],
    "slide_door_three_quarters_left": [{"condition": {"slider": "right", "grasped": 0}, "effect": {"slider": "left"}}],
    "slide_door_slightly_left": [{"condition": {"slider": "right", "grasped": 0}, "effect": {"slider": "left"}}],
    "slide_door_slightly_right": [{"condition": {"slider": "left", "grasped": 0}, "effect": {"slider": "right"}}],
    "slide_door_to_middle": [{"condition": {"slider": ["left", "right"], "grasped": 0}, "effect": {"slider": "left"}}],
    
    # Lifting tasks
    "lift_red_block_table": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "grasped", "grasped": 1}}],
    "lift_blue_block_table": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "grasped", "grasped": 1}}],
    "lift_pink_block_table": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "grasped", "grasped": 1}}],
    
    "lift_red_block_slider": [
        {"condition": {"red_block": "slider_left", "slider": "right", "grasped": 0}, "effect": {"red_block": "grasped", "grasped": 1}},
        {"condition": {"red_block": "slider_right", "slider": "left", "grasped": 0}, "effect": {"red_block": "grasped", "grasped": 1}},
    ],
    "lift_blue_block_slider": [
        {"condition": {"blue_block": "slider_left", "slider": "right", "grasped": 0}, "effect": {"blue_block": "grasped", "grasped": 1}},
        {"condition": {"blue_block": "slider_right", "slider": "left", "grasped": 0}, "effect": {"blue_block": "grasped", "grasped": 1}},
    ],
    "lift_pink_block_slider": [
        {"condition": {"pink_block": "slider_left", "slider": "right", "grasped": 0}, "effect": {"pink_block": "grasped", "grasped": 1}},
        {"condition": {"pink_block": "slider_right", "slider": "left", "grasped": 0}, "effect": {"pink_block": "grasped", "grasped": 1}},
    ],
    
    "lift_red_block_drawer": [{"condition": {"red_block": "drawer", "drawer": "open", "grasped": 0}, "effect": {"red_block": "grasped", "grasped": 1}}],
    "lift_blue_block_drawer": [{"condition": {"blue_block": "drawer", "drawer": "open", "grasped": 0}, "effect": {"blue_block": "grasped", "grasped": 1}}],
    "lift_pink_block_drawer": [{"condition": {"pink_block": "drawer", "drawer": "open", "grasped": 0}, "effect": {"pink_block": "grasped", "grasped": 1}}],
    
    # Positioning tasks (all require blocks on table)
    "position_red_block_center": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_blue_block_center": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_pink_block_center": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "position_red_block_top_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_red_block_top_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_red_block_bottom_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_red_block_bottom_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_blue_block_top_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_blue_block_top_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_blue_block_bottom_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_blue_block_bottom_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_pink_block_top_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "position_pink_block_top_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "position_pink_block_bottom_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "position_pink_block_bottom_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "position_red_block_left_edge": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_red_block_right_edge": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_blue_block_left_edge": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_blue_block_right_edge": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_pink_block_left_edge": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "position_pink_block_right_edge": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "position_red_block_far_left": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_red_block_far_right": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_blue_block_far_left": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_blue_block_far_right": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_pink_block_far_left": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "position_pink_block_far_right": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    "position_red_block_left_side": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_red_block_right_side": [{"condition": {"red_block": "table", "grasped": 0}, "effect": {"red_block": "table"}}],
    "position_blue_block_left_side": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_blue_block_right_side": [{"condition": {"blue_block": "table", "grasped": 0}, "effect": {"blue_block": "table"}}],
    "position_pink_block_left_side": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    "position_pink_block_right_side": [{"condition": {"pink_block": "table", "grasped": 0}, "effect": {"pink_block": "table"}}],
    
    # Placement tasks
    "place_in_slider": [
        {"condition": {"red_block": "grasped", "slider": "right", "grasped": 1}, "effect": {"red_block": "slider_right", "grasped": 0}},
        {"condition": {"red_block": "grasped", "slider": "left", "grasped": 1}, "effect": {"red_block": "slider_left", "grasped": 0}},
        {"condition": {"blue_block": "grasped", "slider": "right", "grasped": 1}, "effect": {"blue_block": "slider_right", "grasped": 0}},
        {"condition": {"blue_block": "grasped", "slider": "left", "grasped": 1}, "effect": {"blue_block": "slider_left", "grasped": 0}},
        {"condition": {"pink_block": "grasped", "slider": "right", "grasped": 1}, "effect": {"pink_block": "slider_right", "grasped": 0}},
        {"condition": {"pink_block": "grasped", "slider": "left", "grasped": 1}, "effect": {"pink_block": "slider_left", "grasped": 0}},
    ],
    "place_in_drawer": [
        {"condition": {"red_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"red_block": "drawer", "grasped": 0}},
        {"condition": {"blue_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"blue_block": "drawer", "grasped": 0}},
        {"condition": {"pink_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"pink_block": "drawer", "grasped": 0}},
    ],
    
    # OOD placement tasks - specific positioning
    "place_red_block_drawer_front": [{"condition": {"red_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"red_block": "drawer", "grasped": 0}}],
    "place_red_block_drawer_back": [{"condition": {"red_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"red_block": "drawer", "grasped": 0}}],
    "place_red_block_drawer_center": [{"condition": {"red_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"red_block": "drawer", "grasped": 0}}],
    "place_red_block_drawer_left": [{"condition": {"red_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"red_block": "drawer", "grasped": 0}}],
    "place_red_block_drawer_right": [{"condition": {"red_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"red_block": "drawer", "grasped": 0}}],
    "place_blue_block_drawer_front": [{"condition": {"blue_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"blue_block": "drawer", "grasped": 0}}],
    "place_blue_block_drawer_back": [{"condition": {"blue_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"blue_block": "drawer", "grasped": 0}}],
    "place_blue_block_drawer_center": [{"condition": {"blue_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"blue_block": "drawer", "grasped": 0}}],
    "place_pink_block_drawer_front": [{"condition": {"pink_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"pink_block": "drawer", "grasped": 0}}],
    "place_pink_block_drawer_back": [{"condition": {"pink_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"pink_block": "drawer", "grasped": 0}}],
    "place_pink_block_drawer_center": [{"condition": {"pink_block": "grasped", "drawer": "open", "grasped": 1}, "effect": {"pink_block": "drawer", "grasped": 0}}],
    
    "place_red_block_slider_left": [{"condition": {"red_block": "grasped", "slider": "left", "grasped": 1}, "effect": {"red_block": "slider_left", "grasped": 0}}],
    "place_red_block_slider_right": [{"condition": {"red_block": "grasped", "slider": "right", "grasped": 1}, "effect": {"red_block": "slider_right", "grasped": 0}}],
    "place_red_block_slider_center": [{"condition": {"red_block": "grasped", "slider": ["left", "right"], "grasped": 1}, "effect": {"red_block": "slider_left", "grasped": 0}}],
    "place_blue_block_slider_left": [{"condition": {"blue_block": "grasped", "slider": "left", "grasped": 1}, "effect": {"blue_block": "slider_left", "grasped": 0}}],
    "place_blue_block_slider_right": [{"condition": {"blue_block": "grasped", "slider": "right", "grasped": 1}, "effect": {"blue_block": "slider_right", "grasped": 0}}],
    "place_blue_block_slider_center": [{"condition": {"blue_block": "grasped", "slider": ["left", "right"], "grasped": 1}, "effect": {"blue_block": "slider_left", "grasped": 0}}],
    "place_pink_block_slider_left": [{"condition": {"pink_block": "grasped", "slider": "left", "grasped": 1}, "effect": {"pink_block": "slider_left", "grasped": 0}}],
    "place_pink_block_slider_right": [{"condition": {"pink_block": "grasped", "slider": "right", "grasped": 1}, "effect": {"pink_block": "slider_right", "grasped": 0}}],
    "place_pink_block_slider_center": [{"condition": {"pink_block": "grasped", "slider": ["left", "right"], "grasped": 1}, "effect": {"pink_block": "slider_left", "grasped": 0}}],
    
    ## New
    "blue_block_above_cabinet": [{"condition": {"blue_block": "table", "slider": "left", "grasped": 1}, "effect": {"blue_block": "slider_top", "grasped": 0}}],
    "red_block_above_cabinet": [{"condition": {"red_block": "table", "slider": "left", "grasped": 1}, "effect": {"red_block": "slider_top", "grasped": 0}}],
    "pink_block_above_cabinet": [{"condition": {"pink_block": "table", "slider": "left", "grasped": 1}, "effect": {"pink_block": "slider_top", "grasped": 0}}],
    "blocks_on_line":[{"condition": {"red_block": "grasped", "blue_block": "table", "grasped": 1}, "effect": {"red_block": "table", "blue_block": "table", "grasped": 0},}],
    "place_all_in_drawer": [{"condition": {"blue_block": "table","red_block": "table","pink_block": ["slider_right", "slider_left"],"drawer": "open","grasped": 0,},"effect": {"blue_block": "drawer", "red_block": "drawer", "grasped": 0}}],
    
    # Light tasks
    "turn_on_lightbulb": [{"condition": {"lightbulb": 0, "grasped": 0}, "effect": {"lightbulb": 1}}],
    "turn_off_lightbulb": [{"condition": {"lightbulb": 1, "grasped": 0}, "effect": {"lightbulb": 0}}],
    "turn_on_led": [{"condition": {"led": 0, "grasped": 0}, "effect": {"led": 1}}],
    "turn_off_led": [{"condition": {"led": 1, "grasped": 0}, "effect": {"led": 0}}],
    
    # Stacking tasks
    "stack_block": [
        {"condition": {"red_block": "grasped", "blue_block": "table", "grasped": 1}, "effect": {"red_block": "stacked_top", "blue_block": "stacked_bottom", "grasped": 0}},
        {"condition": {"red_block": "grasped", "pink_block": "table", "grasped": 1}, "effect": {"red_block": "stacked_top", "pink_block": "stacked_bottom", "grasped": 0}},
        {"condition": {"blue_block": "grasped", "red_block": "table", "grasped": 1}, "effect": {"blue_block": "stacked_top", "red_block": "stacked_bottom", "grasped": 0}},
        {"condition": {"blue_block": "grasped", "pink_block": "table", "grasped": 1}, "effect": {"blue_block": "stacked_top", "pink_block": "stacked_bottom", "grasped": 0}},
        {"condition": {"pink_block": "grasped", "red_block": "table", "grasped": 1}, "effect": {"pink_block": "stacked_top", "red_block": "stacked_bottom", "grasped": 0}},
        {"condition": {"pink_block": "grasped", "blue_block": "table", "grasped": 1}, "effect": {"pink_block": "stacked_top", "blue_block": "stacked_bottom", "grasped": 0}},
    ],
    "unstack_block": [
        {"condition": {"red_block": "stacked_top", "blue_block": "stacked_bottom", "grasped": 0}, "effect": {"red_block": "table", "blue_block": "table"}},
        {"condition": {"red_block": "stacked_top", "pink_block": "stacked_bottom", "grasped": 0}, "effect": {"red_block": "table", "pink_block": "table"}},
        {"condition": {"blue_block": "stacked_top", "red_block": "stacked_bottom", "grasped": 0}, "effect": {"blue_block": "table", "red_block": "table"}},
        {"condition": {"blue_block": "stacked_top", "pink_block": "stacked_bottom", "grasped": 0}, "effect": {"blue_block": "table", "pink_block": "table"}},
        {"condition": {"pink_block": "stacked_top", "red_block": "stacked_bottom", "grasped": 0}, "effect": {"pink_block": "table", "red_block": "table"}},
        {"condition": {"pink_block": "stacked_top", "blue_block": "stacked_bottom", "grasped": 0}, "effect": {"pink_block": "table", "blue_block": "table"}},
    ],
    
    "push_into_drawer": [
        {"condition": {"red_block": "table", "blue_block": ["slider_right", "slider_left"], "pink_block": ["slider_right", "slider_left"], "drawer": "open", "grasped": 0}, "effect": {"red_block": "drawer", "grasped": 0}},
        {"condition": {"blue_block": "table", "red_block": ["slider_right", "slider_left"], "pink_block": ["slider_right", "slider_left"], "drawer": "open", "grasped": 0}, "effect": {"blue_block": "drawer", "grasped": 0}},
        {"condition": {"pink_block": "table", "blue_block": ["slider_right", "slider_left"], "red_block": ["slider_right", "slider_left"], "drawer": "open", "grasped": 0}, "effect": {"pink_block": "drawer", "grasped": 0}},
    ],
}


def check_condition(state, condition):
    """Check if current state satisfies the task condition."""
    for k, v in condition.items():
        if isinstance(v, (str, int)):
            if not state[k] == v:
                return False
        elif isinstance(v, list):
            if not state[k] in v:
                return False
        else:
            raise TypeError
    return True


def update_state(state, effect):
    """Update state based on task effect."""
    next_state = deepcopy(state)
    for k, v in effect.items():
        next_state[k] = v
    return next_state


def valid_task(curr_state, task):
    """Check if a task is valid in the current state and return next states."""
    next_states = []
    for _task in task:
        if check_condition(curr_state, _task["condition"]):
            next_state = update_state(curr_state, _task["effect"])
            next_states.append(next_state)
    return next_states


def get_ood_tasks_from_config():
    """Load OOD task names from the config file."""
    # config_path = Path(__file__).parent.parent.parent / "conf" / "annotations" / "ood_playtable_validation.yaml" 
    config_path = Path(__file__).parent.parent.parent / "conf" / "annotations" / f"{instructions_path}.yaml" 
    # contains functions and checks for task_group
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            return list(config.keys())
    else:
        # Return all tasks defined in ood_tasks if config not found
        return list(ood_tasks.keys())


# def get_ood_sequences_for_state(state, tasks_to_evaluate=None):
#     """
#     Get single-step sequences (length 1) for OOD tasks.
    
#     Args:
#         state: Initial state
#         tasks_to_evaluate: List of task names to evaluate. If None, use all OOD tasks.
    
#     Returns:
#         List of (task_name, next_state) tuples for valid tasks
#     """
#     state = deepcopy(state)
    
#     if tasks_to_evaluate is None:
#         tasks_to_evaluate = get_ood_tasks_from_config()
    
#     results = []
#     for task_name in tasks_to_evaluate:
#         if task_name in ood_tasks:
#             task = ood_tasks[task_name]
#             next_states = valid_task(state, task)
#             if next_states:
#                 # For single-step evaluation, we just need one valid execution
#                 results.append((task_name, next_states[0]))
    
#     return results


def get_ood_sequences(num_sequences_per_task=1, tasks_to_evaluate=None, num_workers=None):
    """
    Generate OOD evaluation sequences (single-step tasks with initial states).
    
    Args:
        num_sequences_per_task: Number of different initial states to test each task
        tasks_to_evaluate: List of specific tasks to evaluate. If None, use all OOD tasks.
        num_workers: Number of parallel workers
    
    Returns:
        List of (initial_state, [task_name]) tuples
    """
    # Generate possible initial conditions for OOD tasks (matching multistep_sequences.py for consistency)
    possible_conditions = {
        "led": [0, 1],
        "lightbulb": [0, 1],
        "slider": ["right", "left"],
        "drawer": ["closed", "open"],
        "red_block": ["table", "slider_right", "slider_left", "grasped"],
        "blue_block": ["table", "slider_right", "slider_left", "grasped"],
        "pink_block": ["table", "slider_right", "slider_left", "grasped"],
        "grasped": [0, 1],
    }

    # Filter for valid initial states (matching multistep_sequences.py validation)
    def is_valid_state(values):
        # Exact same validation as multistep_sequences.py
        grasped = values[7]
        blocks_on_table = sum(1 for block in values[4:7] if block == "table")
        blocks_slider_right = sum(1 for block in values[4:7] if block == "slider_right")
        blocks_slider_left = sum(1 for block in values[4:7] if block == "slider_left")
        blocks_grasped = sum(1 for block in values[4:7] if block == "grasped")
        
        # If grasped=1, exactly one block should be "grasped"
        # If grasped=0, no blocks should be "grasped"
        if grasped == 1 and blocks_grasped != 1:
            return False
        if grasped == 0 and blocks_grasped != 0:
            return False
        
        return (blocks_on_table in [1, 2] and 
                blocks_slider_right < 2 and 
                blocks_slider_left < 2)

    value_combinations = filter(is_valid_state, product(*possible_conditions.values()))
    initial_states = [dict(zip(possible_conditions.keys(), vals)) for vals in value_combinations]
    
    if tasks_to_evaluate is None:
        tasks_to_evaluate = get_ood_tasks_from_config()
    
    logger.info(f"Start generating OOD evaluation sequences for {len(tasks_to_evaluate)} tasks.")
    logger.info(f"Using {len(initial_states)} different initial states.")
    
    results = []
    
    with temp_seed(0):
        for task_name in tasks_to_evaluate:
            if task_name not in ood_tasks:
                logger.warning(f"Task {task_name} not found in ood_tasks definition")
                continue
                
            task_results = []
            task = ood_tasks[task_name]
            
            # Find initial states where this task is valid
            for state in initial_states:
                next_states = valid_task(state, task)
                if next_states:
                    task_results.append((state, task_name))
            
            # Sample up to num_sequences_per_task different initial states for this task
            if task_results:
                np.random.shuffle(task_results)
                selected_results = task_results[:num_sequences_per_task]
                results.extend(selected_results)
                logger.debug(f"Task {task_name}: {len(selected_results)} valid initial states")
            else:
                logger.warning(f"No valid initial states found for task: {task_name}")
    
    logger.info(f"Generated {len(results)} OOD evaluation sequences.")
    return results


def load_ood_annotations():
    """Load OOD annotations from the YAML file."""
    annotations_path = Path(__file__).parent.parent.parent / "conf" / "annotations" / f"{instructions_path}.yaml"
    if annotations_path.exists():
        with open(annotations_path, 'r') as f:
            return yaml.safe_load(f)
    else:
        logger.warning(f"OOD annotations file not found: {annotations_path}")
        return {}


def get_ood_task_to_instructions():
    """Get mapping from task names to list of instructions."""
    annotations = load_ood_annotations()
    task_to_instructions = {}
    
    for task_name, instructions in annotations.items():
        if isinstance(instructions, list):
            task_to_instructions[task_name] = instructions
        else:
            task_to_instructions[task_name] = [instructions]
    
    return task_to_instructions


if __name__ == "__main__":
    # Test the OOD sequence generation
    print("Testing OOD sequence generation...")
    
    # Test with a small subset first
    test_tasks = [
        "rotate_red_block_45_clockwise",
        "open_drawer_halfway", 
        "position_blue_block_center",
        "place_red_block_drawer_front"
    ]
    
    results = get_ood_sequences(num_sequences_per_task=3, tasks_to_evaluate=test_tasks)
    
    print(f"\nGenerated {len(results)} test sequences:")
    for i, (initial_state, task_sequence) in enumerate(results[:10]):
        print(f"{i+1}. Task: {task_sequence}")
        print(f"   Initial state: {initial_state}")
        print()
    
    # Test annotation loading
    print("\nTesting annotation loading...")
    task_to_instructions = get_ood_task_to_instructions()
    print(f"Loaded annotations for {len(task_to_instructions)} tasks")
    
    for task_name in test_tasks:
        if task_name in task_to_instructions:
            instructions = task_to_instructions[task_name]
            print(f"{task_name}: {len(instructions)} instruction(s)")
            if instructions:
                print(f"  Example: '{instructions[0]}'")
    
    # Test full generation (commented out for performance)
    # print("\nTesting full OOD sequence generation...")
    # all_results = get_ood_sequences(num_sequences_per_task=1)
    # print(f"Generated {len(all_results)} total sequences for all OOD tasks")