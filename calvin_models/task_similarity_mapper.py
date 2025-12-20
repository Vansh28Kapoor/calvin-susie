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
            "move_slider_right",
            "turn_on_lightbulb",
            "turn_off_lightbulb"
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
            "move_slider_left",
            "move_slider_right",
            "turn_on_led",
            "turn_off_led",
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


def map_task_to_dissimilar(task_name: str) -> Optional[List[str]]:
    """
    Maps tasks to their corresponding set of dissimilar instructions.
    
    This function returns tasks that are fundamentally different from the input task:
    - Different block colors
    - Different task categories (block manipulation vs drawer/slider vs lights)
    - Different manipulation primitives
    
    Args:
        task_name: Task name to map (e.g., "rotate_red_block_right")
        
    Returns:
        List of dissimilar instruction task names, or None if no mapping exists
    """
    
    # Pattern matching for color-parameterized tasks
    # Extract color if present in task name
    color_match = re.search(r'_(red|blue|pink)_', task_name)
    color = color_match.group(1) if color_match else None
    
    # Helper to get different colors
    def get_other_colors(current_color):
        colors = ['red', 'blue', 'pink']
        return [c for c in colors if c != current_color]
    
    # Rotation tasks (left/right) - return different colors + drawer/slider/light tasks
    if re.match(r'rotate_(\w+)_block_(right|left)', task_name):
        if not color:
            return None
        other_colors = get_other_colors(color)
        return [
            f"lift_{other_colors[0]}_block_table",
            "turn_on_lightbulb",
            "open_drawer",
            f"push_{other_colors[1]}_block_right",
        ]
    
    # Pushing tasks (left/right) - return different colors + drawer/slider/light tasks
    if re.match(r'push_(\w+)_block_(right|left)', task_name):
        if not color:
            return None
        other_colors = get_other_colors(color)
        return [
            f"rotate_{other_colors[0]}_block_right",
            f"lift_{other_colors[1]}_block_slider",
            "move_slider_right",
            "close_drawer",
            "turn_on_lightbulb",
            "unstack_block"
        ]
    
    # Slider movement tasks - return block manipulation and light controls
    if task_name == "move_slider_left":
        return [
            "rotate_red_block_right",
            "push_blue_block_left",
            "lift_pink_block_table",
            "open_drawer",
            "turn_off_led",
            "stack_block"
        ]
    
    if task_name == "move_slider_right":
        return [
            "rotate_blue_block_left",
            "push_pink_block_right",
            "lift_red_block_slider",
            "close_drawer",
            "turn_off_led",
            "unstack_block"
        ]
    
    # Drawer open/close tasks - return slider and block manipulation
    if task_name == "open_drawer":
        return [
            "move_slider_left",
            "rotate_red_block_right",
            "push_blue_block_left",
            "lift_pink_block_table",
            "turn_on_led",
            "stack_block"
        ]
    
    if task_name == "close_drawer":
        return [
            "move_slider_right",
            "rotate_blue_block_left",
            "push_pink_block_right",
            "lift_red_block_table",
            "turn_off_lightbulb",
            "unstack_block"
        ]
    
    # Lifting tasks (from different locations) - return different colors and task types
    if re.match(r'lift_(\w+)_block_(table|slider|drawer)', task_name):
        if not color:
            return None
        other_colors = get_other_colors(color)
        return [
            f"rotate_{other_colors[0]}_block_left",
            f"push_{other_colors[1]}_block_right",
            "move_slider_left",
            "open_drawer",
            "turn_on_led",
            "stack_block"
        ]
    
    # Place in slider - return block manipulation and drawer tasks
    if task_name == "place_in_slider":
        return [
            "rotate_red_block_right",
            "push_blue_block_left",
            "lift_pink_block_table",
            "open_drawer",
            "turn_on_led",
            "stack_block"
        ]
    
    # Place in drawer - return slider and block manipulation
    if task_name == "place_in_drawer":
        return [
            "move_slider_left",
            "rotate_blue_block_right",
            "push_pink_block_left",
            "lift_red_block_table",
            "turn_off_lightbulb",
            "unstack_block"
        ]
    
    # Push into drawer - return slider and block manipulation
    if task_name == "push_into_drawer":
        return [
            "move_slider_right",
            "rotate_pink_block_left",
            "turn_on_led",
            "push_red_block_right",
            "lift_blue_block_slider",
            "stack_block"
        ]
    
    # Stacking/unstacking tasks - return drawer/slider and light controls
    if task_name == "stack_block":
        return [
            "move_slider_left",
            "open_drawer",
            "turn_on_led",
            "turn_on_lightbulb",
            "close_drawer",
            "move_slider_right"
        ]
    
    if task_name == "unstack_block":
        return [
            "move_slider_right",
            "close_drawer",
            "turn_off_led",
            "turn_off_lightbulb",
            "open_drawer",
            "move_slider_left"
        ]
    
    # Lightbulb control tasks - return block manipulation and drawer/slider
    if task_name in ["turn_on_lightbulb", "turn_off_lightbulb"]:
        return [
            "rotate_red_block_right",
            "push_blue_block_left",
            "lift_pink_block_table",
            "open_drawer",
            "stack_block",
            "place_in_slider"
        ]
    
    # LED control tasks - return block manipulation and drawer/slider
    if task_name in ["turn_on_led", "turn_off_led"]:
        return [
            "rotate_blue_block_left",
            "push_pink_block_right",
            "lift_red_block_slider",
            "move_slider_right",
            "close_drawer",
            "unstack_block"
        ]
    
    # Special composite task mappings - return fundamentally different operations
    special_mappings = {
        "place_all_in_drawer": [
            "move_slider_left",
            "turn_on_led",
            "rotate_red_block_right",
            "stack_block"
        ],
        "blocks_on_line": [
            "open_drawer",
            "move_slider_right",
            "turn_on_lightbulb",
            "unstack_block"
        ],
        "blue_block_above_cabinet": [
            "open_drawer",
            "turn_off_led",
            "push_red_block_left",
            "stack_block"
        ]
    }
    
    if task_name in special_mappings:
        return special_mappings[task_name]
    
    # Pattern: position_{color}_block_{anything} - return different colors and task types
    position_match = re.match(r'position_(\w+)_block_', task_name)
    if position_match:
        color = position_match.group(1)
        other_colors = get_other_colors(color)
        return [
            f"lift_{other_colors[0]}_block_table",
            "move_slider_left",
            "open_drawer",
            "turn_on_led",
            "stack_block"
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
