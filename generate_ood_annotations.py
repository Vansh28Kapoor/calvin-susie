#!/usr/bin/env python3
"""
Generate complete OOD annotations from the OOD instructions file.

This script automatically creates YAML annotations for all OOD instructions
by mapping them to appropriate canonical task annotations.

Updates in this version:
- Adds support for novel placement tasks (corner/edge/center/front/back and corners)
- Preserves novel constraint parameters (degrees, partial movements, counts)
- Removes redundancies via shared constants and helper extractors
"""

from pathlib import Path
from collections import defaultdict
import re
from typing import Optional

# Shared constants to avoid redundancy
COLORS = [
    "red", "blue", "pink"
]

SLIDER_SYNONYMS = ["sliding", "slider", "panel", "door", "cabinet"]
PLACEMENT_VERBS = ["place", "put", "set", "deposit", "insert", "stow", "position", "situate"]


def first_color(text: str) -> Optional[str]:
    for c in COLORS:
        if c in text:
            return c
    return None


def detect_container(text: str) -> Optional[str]:
    if "drawer" in text:
        return "drawer"
    if any(word in text for word in SLIDER_SYNONYMS) and "drawer" not in text:
        return "sliding cabinet"
    return None


def detect_region(text: str) -> Optional[str]:
    # Corners (including top/bottom-left/right)
    if "top left corner" in text:
        return "top_left_corner"
    if "top right corner" in text:
        return "top_right_corner"
    if "bottom left corner" in text:
        return "bottom_left_corner"
    if "bottom right corner" in text:
        return "bottom_right_corner"
    if "corner" in text:
        return "corner"

    # Edges
    if "left edge" in text:
        return "left_edge"
    if "right edge" in text:
        return "right_edge"
    if "edge" in text:
        return "edge"

    # Center / middle
    if "exact middle" in text or "exactly in the center" in text:
        return "center"
    if "center" in text or "middle" in text:
        return "center"

    # Sides / front-back
    if "front" in text:
        return "front"
    if "back" in text:
        return "back"
    if "left" in text:
        return "left"
    if "right" in text:
        return "right"
    return None


def instruction_to_task_key(instruction: str) -> str:
    """Convert instruction string to task key for annotation lookup."""
    return instruction.lower().replace(" ", "_").replace(",", "").replace(".", "")


def get_canonical_annotation(instruction: str) -> str:
    """Map an OOD instruction to its task key from ood_playtable_tasks.yaml"""
    instruction_lower = instruction.lower()
    color = first_color(instruction_lower)
    container = detect_container(instruction_lower)
    region = detect_region(instruction_lower)
    
    
    # Novel lifting operations with specific constraints - preserve the constraint
    if "lift" in instruction_lower or "raise" in instruction_lower or "elevate" in instruction_lower or "bring" in instruction_lower and "up" in instruction_lower:
        color_object = f"{color} block" if color and "block" in instruction_lower else None
        if color_object:
            return f"lift_{color}_block_table"
    
    # Novel stacking operations with specific constraints - preserve the constraint
    if any(word in instruction_lower for word in ["stack", "pile", "place on top", "build a tower"]):
        found_colors = [c for c in COLORS if c in instruction_lower]
        if len(found_colors) >= 2 and "block" in instruction_lower:
            return "stack_block"

    
    # Novel rotation variations with specific degrees - preserve the constraint
    if any(word in instruction_lower for word in ["degrees", "45", "90", "180", "270"]) and any(word in instruction_lower for word in ["rotate", "turn", "spin"]):
        # For novel degree-based rotations, return task keys
        if color is None:
            color = first_color(instruction_lower) or "red"
        if "45 degrees clockwise" in instruction_lower or "45 degrees to the right" in instruction_lower:
            return f"rotate_{color}_block_45_clockwise"
        if "45 degrees counterclockwise" in instruction_lower or "45 degrees to the left" in instruction_lower:
            return f"rotate_{color}_block_45_counterclockwise"
        if "90 degrees clockwise" in instruction_lower:
            return f"rotate_{color}_block_90_clockwise"
        if "90 degrees counterclockwise" in instruction_lower:
            return f"rotate_{color}_block_90_counterclockwise"
        if "180 degrees" in instruction_lower:
            if "counterclockwise" in instruction_lower or "counter-clockwise" in instruction_lower:
                return f"rotate_{color}_block_180_counterclockwise"
            if "clockwise" in instruction_lower:
                return f"rotate_{color}_block_180_clockwise"
            return f"rotate_{color}_block_180"
        if "270 degrees" in instruction_lower:
            if "counterclockwise" in instruction_lower or "counter-clockwise" in instruction_lower:
                return f"rotate_{color}_block_270_counterclockwise"
            else:
                return f"rotate_{color}_block_270_clockwise"
    
    # Partial rotation variations - preserve the constraint
    if any(word in instruction_lower for word in ["halfway", "quarter", "three quarters"]) and any(word in instruction_lower for word in ["rotate", "turn"]):
        if color is None:
            color = first_color(instruction_lower) or "red"
        if "halfway" in instruction_lower:
            if any(word in instruction_lower for word in ["left", "counterclockwise"]):
                return f"rotate_{color}_block_halfway_left"
            else:
                return f"rotate_{color}_block_halfway_right"
        elif "quarter turn" in instruction_lower:
            if "left" in instruction_lower:
                return f"rotate_{color}_block_quarter_left"
            else:
                return f"rotate_{color}_block_quarter_right"
        elif "three quarters" in instruction_lower:
            if "left" in instruction_lower:
                return f"rotate_{color}_block_three_quarters_left"
            else:
                return f"rotate_{color}_block_three_quarters_right"
    
    # Regular rotation variations - clockwise/right (fallback for non-degree instructions)
    if any(word in instruction_lower for word in ["clockwise", "to the right", "right"]) and any(word in instruction_lower for word in ["rotate", "turn", "spin", "twist"]) and "degrees" not in instruction_lower:
        if color:
            return f"rotate_{color}_block_right"
    
    # Regular rotation variations - counterclockwise/left (fallback for non-degree instructions)
    if any(word in instruction_lower for word in ["counterclockwise", "to the left", "left"]) and any(word in instruction_lower for word in ["rotate", "turn", "spin", "twist"]) and "degrees" not in instruction_lower:
        if color:
            return f"rotate_{color}_block_left"
    
    # Novel placement tasks – preserve region and container constraints (placed early to avoid being captured by other rules)
    if any(v in instruction_lower for v in PLACEMENT_VERBS):
        if color is None and "block" in instruction_lower:
            color = first_color(instruction_lower) or "red"
        if color and "block" in instruction_lower:
            # Determine container or default surface
            surface = container or "table"
            # Container-specific canonical forms
            if surface == "drawer":
                if region == "corner":
                    return f"place_{color}_block_drawer_front"
                if region == "edge":
                    return f"place_{color}_block_drawer_front"
                if region == "front":
                    return f"place_{color}_block_drawer_front"
                if region == "back":
                    return f"place_{color}_block_drawer_back"
                if region == "center":
                    return f"place_{color}_block_drawer_center"
                if region == "left":
                    return f"place_{color}_block_drawer_left"
                if region == "right":
                    return f"place_{color}_block_drawer_right"
                # Generic drawer placement
                return "place_in_drawer"
            elif surface == "sliding cabinet":
                if region == "left":
                    return f"place_{color}_block_slider_left"
                if region == "right":
                    return f"place_{color}_block_slider_right"
                if region == "center":
                    return f"place_{color}_block_slider_center"
                # Generic sliding cabinet placement
                return "place_in_slider"
            else:  # table/default surface
                if region in ("left_edge", "right_edge", "edge"):
                    if region == "left_edge":
                        return f"position_{color}_block_left_edge"
                    if region == "right_edge":
                        return f"position_{color}_block_right_edge"
                    return f"position_{color}_block_left_edge"
                if region == "center":
                    return f"position_{color}_block_center"
                if region in ("top_left_corner", "top_right_corner", "bottom_left_corner", "bottom_right_corner"):
                    corner_name = region.replace("_corner", "")
                    return f"position_{color}_block_{corner_name}"
                if region == "left":
                    return f"position_{color}_block_left_side"
                if region == "right":
                    return f"position_{color}_block_right_side"
                # Generic table placement
                return f"position_{color}_block_center"

    # Pushing/moving variations - left
    if any(word in instruction_lower for word in ["left", "leftward"]) and any(word in instruction_lower for word in ["push", "shove", "nudge", "drive", "force", "move", "position", "shift"]):
        if color:
            return f"push_{color}_block_left"
    
    # Pushing/moving variations - right
    if any(word in instruction_lower for word in ["right", "rightward"]) and any(word in instruction_lower for word in ["push", "shove", "nudge", "drive", "force", "move", "position", "shift"]):
        if color:
            return f"push_{color}_block_right"
    
    # Novel drawer operations with specific constraints - preserve the constraint
    if "drawer" in instruction_lower:
        if "halfway" in instruction_lower or "midway" in instruction_lower:
            if any(word in instruction_lower for word in ["open", "pull", "extend"]):
                return "open_drawer_halfway"
            elif any(word in instruction_lower for word in ["close", "shut", "push"]):
                return "close_drawer_halfway"
        elif "partially" in instruction_lower:
            if any(word in instruction_lower for word in ["open", "pull"]):
                return "open_drawer_slightly"
            elif any(word in instruction_lower for word in ["close", "shut"]):
                return "close_drawer_slightly"
        elif "exactly" in instruction_lower and "halfway" in instruction_lower:
            if any(word in instruction_lower for word in ["open", "pull"]):
                return "open_drawer_halfway"
            elif any(word in instruction_lower for word in ["close", "shut"]):
                return "close_drawer_halfway"
        # Fallback to regular drawer operations
        elif any(word in instruction_lower for word in ["pull", "slide", "extend", "open", "access"]):
            return "open_drawer"
        elif any(word in instruction_lower for word in ["shut", "close", "seal", "push", "retract"]):
            return "close_drawer"
    
    # Novel slider operations with specific constraints - preserve the constraint
    if any(word in instruction_lower for word in ["sliding", "slider", "panel", "door", "cabinet"]) and "drawer" not in instruction_lower:
        if "halfway" in instruction_lower:
            return "slide_door_halfway_left"
        elif "quarter" in instruction_lower:
            return "slide_door_quarter_left"
        elif any(word in instruction_lower for word in ["middle", "center", ]):
            return "slide_door_to_middle"
        # Fallback to regular slider operations
        elif any(word in instruction_lower for word in ["left", "leftward"]):
            return "move_slider_left"
        elif any(word in instruction_lower for word in ["right", "rightward"]):
            return "move_slider_right"
    
    # (Placement block moved above to avoid being shadowed)
    
    # Stacking operations (generic)
    if any(word in instruction_lower for word in ["stack", "pile", "tower", "layer", "build"]):
        return "stack_block"
    
    # Light bulb operations - on
    if any(word in instruction_lower for word in ["activate", "switch on", "power on", "illuminate", "enable"]) and any(word in instruction_lower for word in ["light bulb", "bulb"]):
        return "turn_on_lightbulb"
    
    # Light bulb operations - off  
    if any(word in instruction_lower for word in ["deactivate", "switch off", "power off", "extinguish", "disable"]) and any(word in instruction_lower for word in ["light bulb", "bulb"]):
        return "turn_off_lightbulb"
    
    # LED operations - on
    if any(word in instruction_lower for word in ["activate", "switch on", "power on", "illuminate", "enable"]) and any(word in instruction_lower for word in ["led", "led light"]):
        return "turn_on_led"
    
    # LED operations - off
    if any(word in instruction_lower for word in ["deactivate", "switch off", "power off", "extinguish", "disable"]) and any(word in instruction_lower for word in ["led", "led light"]):
        return "turn_off_led"

    # Toggle light with counts
    if "light bulb" in instruction_lower and ("toggle" in instruction_lower or "switch" in instruction_lower or "turn" in instruction_lower and ("on and then off" in instruction_lower or "off and then on" in instruction_lower)):
        if any(x in instruction_lower for x in ["twice", "2 times", "two times"]):
            return "turn_on_lightbulb"
        if "on and then off" in instruction_lower:
            return "turn_on_lightbulb"
        if "off and then on" in instruction_lower:
            return "turn_off_lightbulb"
    
    # Compound instructions - map to first action
    if "first open the drawer" in instruction_lower:
        return "open_drawer"
    
    if instruction_lower.startswith("grab") and "then deposit" in instruction_lower:
        if "red" in instruction_lower:
            return "lift_red_block_table"
        elif "blue" in instruction_lower:
            return "lift_blue_block_table"
        elif "pink" in instruction_lower:
            return "lift_pink_block_table"
    
    if instruction_lower.startswith("lift") and "then rotate" in instruction_lower:
        if "red" in instruction_lower:
            return "lift_red_block_table"
        elif "blue" in instruction_lower:
            return "lift_blue_block_table"
        elif "pink" in instruction_lower:
            return "lift_pink_block_table"
    
    if "open the sliding cabinet" in instruction_lower:
        return "move_slider_left"
    
    if "move the slider" in instruction_lower and "then place" in instruction_lower:
        if "left" in instruction_lower:
            return "move_slider_left"
        else:
            return "move_slider_right"
    
    # Default fallback
    print(f"Warning: No mapping found for instruction: '{instruction}'")
    return "lift_red_block_table"  # Safe default


def main():
    """Generate complete OOD annotations."""
    # Load OOD instructions
    ood_instructions_file = Path("instructions_split_D_ood.txt")
    with open(ood_instructions_file, 'r') as f:
        ood_instructions = [line.strip() for line in f if line.strip()]
    
    print(f"Processing {len(ood_instructions)} OOD instructions...")
    
    # Generate annotations
    annotations = defaultdict(list)
    mapping_stats = defaultdict(int)
    
    for instruction in ood_instructions:
        task_key = get_canonical_annotation(instruction)
        annotations[task_key].append(instruction)
        mapping_stats[task_key] += 1
    
    # Write YAML annotations
    output_file = Path("calvin_models/conf/annotations/ood_playtable_validation.yaml")
    
    with open(output_file, 'w') as f:
        f.write("# OOD (Out-of-Distribution) Task Annotations for Split D Evaluation\n")
        f.write("# These map novel instruction variations to existing task categories for evaluation\n\n")
        
        for task_key, annotation_list in sorted(annotations.items()):
            f.write(f'{task_key}: {annotation_list}\n')
    
    print(f"Generated {len(annotations)} annotations")
    print(f"Saved to: {output_file}")
    
    print(f"\nMapping statistics:")
    for task_key, count in sorted(mapping_stats.items(), key=lambda x: x[1], reverse=True):
        print(f"  {count:3} -> '{task_key}'")


if __name__ == "__main__":
    main()