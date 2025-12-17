#!/usr/bin/env python3
"""
Task similarity mapper for CALVIN dataset instructions.
Maps tasks to their similar/related instructions based on manipulation patterns.
"""

import re
from typing import List, Optional


def map_task_to_similar(task_name: str) -> Optional[List[str]]:
    """
    Maps tasks to their corresponding set of similar instructions.
    
    This function handles various types of mappings based on manipulation similarity:
    - Rotation tasks map to pushing, lifting, and placement tasks
    - Pushing tasks map to rotation, lifting, and placement tasks
    - Slider tasks map to each other and placement
    - Drawer tasks map to each other and related operations
    - Lifting tasks map to pushing and other lifting variants
    - Stacking tasks map to manipulation primitives
    - Light control tasks map to each other
    
    Args:
        task_name: Task name to map (e.g., "rotate_red_block_right")
        
    Returns:
        List of similar instruction task names, or None if no mapping exists
    """
    
    # Pattern matching for color-parameterized tasks
    # Extract color if present in task name
    color_match = re.search(r'_(red|blue|pink)_', task_name)
    color = color_match.group(1) if color_match else None
    
    # Rotation tasks (left/right)
    if re.match(r'rotate_(\w+)_block_(right|left)', task_name):
        if not color:
            return None
        return [
            f"push_{color}_block_right",
            f"push_{color}_block_left",
            f"lift_{color}_block_table",
            "push_into_drawer",
            "place_in_slider",
            "place_in_drawer"
        ]
    
    # Pushing tasks (left/right)
    if re.match(r'push_(\w+)_block_(right|left)', task_name):
        if not color:
            return None
        return [
            f"rotate_{color}_block_right",
            f"rotate_{color}_block_left",
            f"lift_{color}_block_table",
            "push_into_drawer",
            "place_in_slider",
            "place_in_drawer"
        ]
    
    # Slider movement tasks
    if task_name == "move_slider_left":
        return [
            "place_in_slider",
            "move_slider_right"
        ]
    
    if task_name == "move_slider_right":
        return [
            "place_in_slider",
            "move_slider_left"
        ]
    
    # Drawer open/close tasks
    if task_name in ["open_drawer", "close_drawer"]:
        return [
            "push_into_drawer",
            "place_in_drawer"
        ]
    
    # Lifting tasks (from different locations)
    if re.match(r'lift_(\w+)_block_(table|slider|drawer)', task_name):
        if not color:
            return None
        return [
            f"push_{color}_block_right",
            f"push_{color}_block_left",
            f"lift_{color}_block_table"
        ]
    
    # Place in slider
    if task_name == "place_in_slider":
        return [
            "move_slider_left",
            "move_slider_right"
        ]
    
    # Place in drawer
    if task_name == "place_in_drawer":
        return [
            "push_into_drawer",
            "open_drawer",
            "close_drawer"
        ]
    
    # Push into drawer
    if task_name == "push_into_drawer":
        return [
            "place_in_drawer",
            "open_drawer",
            "close_drawer"
        ]
    
    # Stacking/unstacking tasks
    if task_name in ["stack_block", "unstack_block"]:
        return [
            "lift_red_block_table",
            "rotate_red_block_right",
            "rotate_red_block_left",
            "push_into_drawer",
            "place_in_slider",
            "place_in_drawer"
        ]
    
    # Lightbulb control tasks
    if task_name in ["turn_on_lightbulb", "turn_off_lightbulb"]:
        return [
            "turn_on_led",
            "turn_off_led"
        ]
    
    # LED control tasks
    if task_name in ["turn_on_led", "turn_off_led"]:
        return [
            "turn_on_lightbulb",
            "turn_off_lightbulb"
        ]
    
    # Special composite task mappings (from your example)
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
    
    if task_name in special_mappings:
        return special_mappings[task_name]
    
    # Pattern: position_{color}_block_{anything}
    position_match = re.match(r'position_(\w+)_block_', task_name)
    if position_match:
        color = position_match.group(1)
        return [
            f"rotate_{color}_block_right",
            f"push_{color}_block_right",
            f"lift_{color}_block_table"
        ]
    
    # No mapping found
    return None


def get_all_similar_tasks(task_list: List[str]) -> dict:
    """
    Maps a list of tasks to their similar instructions.
    
    Args:
        task_list: List of task names
        
    Returns:
        Dictionary mapping each task to its list of similar tasks
    """
    similarity_map = {}
    for task in task_list:
        similar = map_task_to_similar(task)
        if similar:
            similarity_map[task] = similar
    return similarity_map


# Example usage and testing
if __name__ == "__main__":
    # Test cases
    test_tasks = [
        "rotate_red_block_right",
        "push_blue_block_left",
        "move_slider_left",
        "open_drawer",
        "lift_pink_block_table",
        "stack_block",
        "turn_on_led",
        "place_all_in_drawer",
        "position_red_block_middle"
    ]
    
    print("Task Similarity Mappings:")
    print("=" * 80)
    
    for task in test_tasks:
        similar = map_task_to_similar(task)
        if similar:
            print(f"\n{task}:")
            for sim_task in similar:
                print(f"  → {sim_task}")
        else:
            print(f"\n{task}: No similar tasks found")
    
    print("\n" + "=" * 80)
