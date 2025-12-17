#!/usr/bin/env python3
"""
Generate Out-of-Distribution (OOD) instructions for CALVIN Split D evaluation.

This script creates novel instruction variations that:
1. Are not present in training splits A/B/C 
2. Test semantic understanding and generalization
3. Map to existing task primitives in the evaluation framework
4. Provide challenging OOD evaluation scenarios

The goal is to test whether models can handle novel instruction phrasings
and semantic variations they haven't seen during training.
"""

import json
import random
from typing import List, Dict, Set
from pathlib import Path


def load_instruction_split(split: str) -> Set[str]:
    """Load instructions from a split file."""
    split_file = Path(f"instruction_split/instructions_split_{split}.txt")
    with open(split_file, 'r') as f:
        return set(line.strip() for line in f if line.strip())


def generate_manipulation_ood_instructions() -> List[str]:
    """Generate OOD instructions for manipulation tasks."""
    ood_instructions = []
    
    # Novel phrasings for block manipulation
    base_manipulations = [

        
        # Lifting variations
        "get hold and lift the {} block", 
        "elevate the {} block",
        "raise the {} block upward",
        "bring the {} block up",
        
        # Rotation variations  
        "turn the {} block in a clockwise direction",
        "turn the {} block counterclockwise",
        "spin the {} block to the left",
        "spin the {} block to the right", 
        "rotate the {} block clockwise",
        "rotate the {} block counterclockwise",
        
        # Pushing variations
        "shove the {} block to the left",
        "shove the {} block to the right", 
    ]
    
    # NOVEL TASK VARIATIONS - specific degrees and parameters
    novel_rotation_tasks = [
        # Specific rotation angles
        "rotate the {} block 45 degrees clockwise",
        "rotate the {} block 45 degrees counterclockwise", 
        "rotate the {} block 90 degrees clockwise",
        "rotate the {} block 90 degrees counterclockwise",
        "rotate the {} block 180 degrees clockwise",
        "rotate the {} block 180 degrees counterclockwise",
        "rotate the {} block 270 degrees clockwise",
        "rotate the {} block 270 degrees counterclockwise",
        
        # Partial rotations
        "rotate the {} block halfway to the left",
        "rotate the {} block halfway to the right",
        "rotate the {} block a quarter turn left", 
        "rotate the {} block a quarter turn right",
        "rotate the {} block three quarters left",
        "rotate the {} block three quarters right",
    ]
    
    
    # NOVEL PUSHING TASKS - specific distances and speeds
    novel_pushing_tasks = [
        
        # Directional precision
        "push the {} block to the left edge",
        "push the {} block to the right edge",
        "push the {} block to the far left",
        "push the {} block to the far right",
    ]
    
    colors = ["red", "blue", "pink"]
    
    # Add base manipulation variations
    for template in base_manipulations:
        for color in colors:
            ood_instructions.append(template.format(color))
    
    # Add novel rotation tasks with specific parameters
    for template in novel_rotation_tasks:
        for color in colors:
            ood_instructions.append(template.format(color))
    
    # Add novel pushing tasks with specific parameters
    for template in novel_pushing_tasks:
        for color in colors:
            ood_instructions.append(template.format(color))
    
    return ood_instructions


def generate_container_ood_instructions() -> List[str]:
    """Generate OOD instructions for container interactions."""
    ood_instructions = []
    
    # Novel phrasings for drawer operations
    drawer_operations = [
        "pull open the drawer",
        "open up the drawer",
        "access the drawer contents",
        "shut the drawer completely",
        "close the drawer tight",
        "seal the drawer",
        "push the drawer in",
        "retract the drawer",
    ]
    
    # NOVEL DRAWER TASKS - partial operations and specific positions
    novel_drawer_tasks = [
        # Partial drawer operations
        "pull the drawer halfway open",
        "pull the drawer midway", 
        "open the drawer partially",
        "open the drawer slightly",
        "open the drawer just a little",
        "close the drawer halfway",
        "close the drawer partially", 
        "close the drawer most of the way",
        "close the drawer almost completely",
        # Specific drawer positions
        
    ]
    
    # Novel phrasings for slider operations  
    slider_operations = [
        "move the sliding panel to the left",
        "move the sliding panel to the right",
        "shift the slider leftward",
        "shift the slider rightward", 
        "slide the panel left",
        "slide the panel right",
        "push the sliding door left",
        "push the sliding door right",
        "move the cabinet door left",
        "move the cabinet door right",
    ]
    
    # NOVEL SLIDER TASKS - partial movements and specific positions
    novel_slider_tasks = [
        # Partial slider movements
        "slide the door halfway to the left",
        "slide the door halfway to the right",
        "slide the door partially left",
        "slide the door partially right", 
        "slide the door slightly left",
        "slide the door slightly right",
        "slide the door a little to the left",
        "slide the door a little to the right",
        
        # Specific slider positions
        "slide the door to the center position",
        "slide the door to the middle",
    ]
    
    ood_instructions.extend(drawer_operations)
    ood_instructions.extend(novel_drawer_tasks)
    ood_instructions.extend(slider_operations)
    ood_instructions.extend(novel_slider_tasks)
    
    return ood_instructions


def generate_placement_ood_instructions() -> List[str]:
    """Generate OOD instructions for placement tasks.""" 
    ood_instructions = []
    
    # Novel phrasings for placement
    placement_templates = [
        "deposit the {} block in the drawer",
        "deposit the {} block in the sliding cabinet",
        "position the {} block inside the drawer",
        "position the {} block inside the sliding cabinet",
        "place the {} block within the drawer",
        "place the {} block within the sliding cabinet",
        "situate the {} block in the drawer",
        "situate the {} block in the sliding cabinet",
    ]
    
    # NOVEL PLACEMENT TASKS - specific positions and arrangements
    novel_placement_tasks = [
        # Specific placement positions
        "place the {} block in the front of the drawer",
        "place the {} block in the back of the drawer", 
        "place the {} block in the center of the drawer",
        # "place the {} block in the corner of the drawer", # should specify corner
        "place the {} block at the edge of the drawer",
        "place the {} block deep in the drawer",
        
        "place the {} block in the left side of the sliding cabinet",
        "place the {} block in the right side of the sliding cabinet",
        "place the {} block in the center of the sliding cabinet",
    ]
    
    colors = ["red", "blue", "pink"]
    
    for template in placement_templates:
        for color in colors:
            ood_instructions.append(template.format(color))
    
    for template in novel_placement_tasks:
        for color in colors:
            ood_instructions.append(template.format(color))
    
    # NOVEL STACKING TASKS - specific arrangements and heights
    
    # novel_stacking_instructions = [
    #     "stack the {0} block on top of the {1} block",
    #     "pile the {0} block on the {1} block",
    #     "put the {0} block on the stack of {1} block",
    #     "build a tower with the {0} block on the {1} block",
    # ]
    # from itertools import permutations
    # ood_instructions = [
    #     template.format(c1, c2)
    #     for template in novel_stacking_instructions
    #     for c1, c2 in permutations(colors, 2)
    # ]
    
    return ood_instructions


def generate_lighting_ood_instructions() -> List[str]:
    """Generate OOD instructions for lighting controls."""
    ood_instructions = []
    
    # Novel phrasings for light controls
    light_operations = [
        "activate the light bulb",
        "activate the LED light", 
        "deactivate the light bulb",
        "deactivate the LED light",
        "switch on the light bulb",
        "switch on the LED",
        "switch off the light bulb", 
        "switch off the LED",
        "power on the light bulb",
        "power on the LED light",
        "power off the light bulb",
        "power off the LED light",
        "illuminate with the light bulb",
        "illuminate with the LED",
    ]
    
    # NOVEL LIGHTING TASKS - timing and sequences
    novel_lighting_tasks = [
        
        # Multiple toggle operations
        "toggle the light bulb twice",
        "turn the light bulb on and then off",
        "turn the light bulb off and then on",
    ]
    
    ood_instructions.extend(light_operations)
    ood_instructions.extend(novel_lighting_tasks)
    
    return ood_instructions


def generate_spatial_ood_instructions() -> List[str]:
    """Generate OOD instructions with novel spatial descriptions."""
    ood_instructions = []
    
    # Spatial relationship instructions
    spatial_instructions = [
        "move the red block towards the left side",
        "move the blue block towards the left side", 
        "move the pink block towards the left side",
        "move the red block towards the right side",
        "move the blue block towards the right side",
        "move the pink block towards the right side",
        "position the red block on the left",
        "position the blue block on the left",
        "position the pink block on the left", 
        "position the red block on the right",
        "position the blue block on the right",
        "position the pink block on the right",
        "shift the red block leftward",
        "shift the blue block leftward",
        "shift the pink block leftward",
        "shift the red block rightward", 
        "shift the blue block rightward",
        "shift the pink block rightward",
    ]
    
    # NOVEL SPATIAL TASKS - specific positions and arrangements
    novel_spatial_tasks = [
        # Precise spatial positioning
        "place the {} block exactly in the center",
        "place the {} block at the exact left edge", 
        "place the {} block at the exact right edge",
        "place the {} block in the exact middle",
        "position the {} block at the top left corner",
        "position the {} block at the top right corner",
        "position the {} block at the bottom left corner",
        "position the {} block at the bottom right corner",
    ]
    
    colors = ["red", "blue", "pink"]
    
    ood_instructions.extend(spatial_instructions)
    
    for template in novel_spatial_tasks:
        for color in colors:
            ood_instructions.append(template.format(color))
    
    return ood_instructions



def filter_novel_instructions(ood_instructions: List[str], existing_instructions: Set[str]) -> List[str]:
    """Filter out instructions that already exist in training splits."""
    novel_instructions = []
    
    for instruction in ood_instructions:
        if instruction not in existing_instructions:
            novel_instructions.append(instruction)
        else:
            print(f"Filtered existing instruction: {instruction}")
    
    return novel_instructions


def main():
    """Generate and save OOD instructions for split D evaluation."""
    print("Loading existing instruction splits...")
    
    # Load existing instructions from A/B/C
    split_a = load_instruction_split('A')
    split_b = load_instruction_split('B') 
    split_c = load_instruction_split('C')
    split_d = load_instruction_split('D')
    
    # Combine all training split instructions
    existing_instructions = split_a | split_b | split_c | split_d
    # Generate different categories of OOD instructions
    print("\nGenerating OOD instructions...")
    
    manipulation_ood = generate_manipulation_ood_instructions()
    container_ood = generate_container_ood_instructions()
    placement_ood = generate_placement_ood_instructions()
    lighting_ood = generate_lighting_ood_instructions()
    spatial_ood = generate_spatial_ood_instructions()
    
    # Combine all OOD instructions
    all_ood = manipulation_ood + container_ood + placement_ood + lighting_ood + spatial_ood

    # Filter out instructions that already exist
    novel_ood = filter_novel_instructions(all_ood, existing_instructions)
    
    print(f"\nFiltered to {len(novel_ood)} novel OOD instructions")
    
    # Save OOD instructions
    output_file = Path("instructions_split_D_ood.txt")
    
    with open(output_file, 'w') as f:
        for instruction in sorted(novel_ood):
            f.write(f"{instruction}\n")
    
    print(f"Saved OOD instructions to {output_file}")
    
    # Generate a mapping for evaluation purposes
    evaluation_mapping = {
        "manipulation": [inst for inst in novel_ood if any(word in inst.lower() 
                        for word in ["grab", "grasp", "lift", "rotate", "turn", "spin", "twist", "elevate", "raise", "hoist"])],
        "container": [inst for inst in novel_ood if any(word in inst.lower() 
                     for word in ["drawer", "slide", "sliding", "panel", "cabinet", "door"])],
        "placement": [inst for inst in novel_ood if any(word in inst.lower() 
                     for word in ["deposit", "insert", "stow", "position", "situate", "stack", "pile", "put", "build"])],
        "lighting": [inst for inst in novel_ood if any(word in inst.lower() 
                    for word in ["light", "led", "bulb", "activate", "deactivate", "switch", "power", "illuminate"])],
        "compound": [inst for inst in novel_ood if any(word in inst.lower() 
                    for word in ["first", "then", "and then"])],
        "spatial": [inst for inst in novel_ood if any(word in inst.lower() 
                   for word in ["towards", "leftward", "rightward", "position", "shift"])],
        "constraint": [inst for inst in novel_ood if any(word in inst.lower()
                      for word in ["exactly", "halfway", "degrees", "slowly", "quickly", "gently", "hold", "pause", "ensure", "confirm", "verify", "check"])]
    }
    
    # Save the categorized mapping 
    mapping_file = Path("ood_instruction_mapping.json")
    with open(mapping_file, 'w') as f:
        json.dump(evaluation_mapping, f, indent=2)
    
    print(f"Saved categorized OOD mapping to {mapping_file}")
    
    # Print summary statistics
    print(f"\nOOD Instruction Categories:")
    for category, instructions in evaluation_mapping.items():
        print(f"  {category}: {len(instructions)} instructions")
    
    print(f"\nSample OOD instructions:")
    for i, instruction in enumerate(random.sample(novel_ood, min(10, len(novel_ood)))):
        print(f"  {i+1}. {instruction}")


if __name__ == "__main__":
    main()