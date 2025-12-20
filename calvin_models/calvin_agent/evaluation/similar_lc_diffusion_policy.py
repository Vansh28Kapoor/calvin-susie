import json
from jaxrl_m.vision import encoders
from jaxrl_m.data.calvin_dataset import CalvinDataset
import jax
from jaxrl_m.agents import agents
from jaxrl_m.data.text_processing import text_processors
import numpy as np
import os
import orbax.checkpoint
import tensorflow as tf
class SimilarImaginationPolicy:
    
    def __init__(self, use_attention=False, NUM_SIMILAR_INSTRUCTIONS=2):
        # We need to first create a dataset object to supply to the agent
        self.use_attention = use_attention
        self.NUM_SIMILAR_INSTRUCTIONS = NUM_SIMILAR_INSTRUCTIONS
        train_paths = [[
            "mini_dataset_similar/imagination_aug_susieprocessed_tfrecords_20step_training_A_traj0.tfrecord",
            "mini_dataset_similar/imagination_aug_susieprocessed_tfrecords_20step_training_A_traj1.tfrecord"
        ]]

        dataset_kwargs = dict(
            shuffle_buffer_size=5000,  # Reduced from 25000
            prefetch_num_batches=5,    # Reduced from 20
            augment=True,
            augment_next_obs_goal_differently=False,
            augment_kwargs=dict(
                random_resized_crop=dict(scale=[0.8, 1.0], ratio=[0.9, 1.1]),
                random_brightness=[0.2],
                random_contrast=[0.8, 1.2],
                random_saturation=[0.8, 1.2],
                random_hue=[0.1],
                augment_order=[
                    "random_resized_crop",
                    "random_brightness",
                    "random_contrast",
                    "random_saturation",
                    "random_hue",
                ],
            ),
            goal_relabeling_strategy="delta_goals",
            goal_relabeling_kwargs=dict(goal_delta=[0, 20]),
            load_language=True,
            skip_unlabeled=True,
            relabel_actions=False,
            act_pred_horizon=4,
            obs_horizon=1,
            load_susie_goal_images=False,
            load_img_similar_instruct = True,
        )

        ACT_MEAN = [
            2.9842544e-04,
            -2.6099570e-04,
            -1.5863389e-04,
            5.8916201e-05,
            -4.4560504e-05,
            8.2349771e-04,
            9.4075650e-02,
        ]

        ACT_STD = [
            0.27278143,
            0.23548537,
            0.2196189,
            0.15881406,
            0.17537235,
            0.27875036,
            1.0049515,
        ]

        PROPRIO_MEAN = [ # We don't actually use proprio so we're using dummy values for this
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]

        PROPRIO_STD = [ # We don't actually use proprio so we're using dummy values for this
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]

        ACTION_PROPRIO_METADATA = {
            "action": {
                "mean": ACT_MEAN,
                "std": ACT_STD,
                "min": ACT_MEAN,
                "max": ACT_STD
            },
            "proprio": {
                "mean": PROPRIO_MEAN,
                "std": PROPRIO_STD,
                "min": PROPRIO_MEAN,
                "max": PROPRIO_STD
            }
        }

        action_metadata = {
            "mean": ACT_MEAN,
            "std": ACT_STD,
        }

        train_data = CalvinDataset(
            train_paths,
            42,
            batch_size=64,  # Reduced from 256 to reduce memory usage
            num_devices=1,
            train=True,
            action_proprio_metadata=ACTION_PROPRIO_METADATA,
            sample_weights=None,
            **dataset_kwargs,
        )
        train_data_iter = train_data.iterator()
        example_batch = next(train_data_iter)

        # Initialize text processor for language conditioning
        self.text_processor = text_processors["muse_embedding"]()
        
        # The dataset returns raw language strings in goals, but the agent expects embeddings
        # Convert the language strings to embeddings for agent initialization
        assert "goals" in example_batch and "language" in example_batch["goals"] and "language_with_similar" in example_batch["goals"], \
            "Expected 'language' and 'language_with_similar' in example_batch['goals']"

        example_batch["goals"]["language"] = self.text_processor.encode(example_batch["goals"]["language"]) ## Even here len(get_shape(batch["goals"]["language"])) is 2; (B,1)
        
        # language_with_similar has shape (B, I) where B=batch_size, I=num_instructions
        # We need to flatten it, encode, then reshape back to (B, I, E) where E=embedding_dim
        lang = example_batch["goals"]["language_with_similar"]
        original_shape = tf.shape(lang)
        # Flatten to 1D list of strings
        flat = tf.reshape(lang, [-1])
        # Encode all strings
        enc = self.text_processor.encode(flat)
        # Reshape back to (B, I, E)
        enc = tf.reshape(enc, [original_shape[0], original_shape[1], -1])
        example_batch["goals"]["language_with_similar"] = enc

        # Next let's initialize the agent - this is the key difference for lc_ddpm_bc
        agent_kwargs = dict(
            score_network_kwargs=dict(
                time_dim=32,
                num_blocks=3,
                dropout_rate=0.1,
                hidden_dim=256,
                use_layer_norm=True,
            ),
            language_conditioned=True,
            imagination_augmented=True, # Key difference: language conditioned + imagination augmented
            use_attention_in_imagination=use_attention, 
            num_similar_instructions_used=NUM_SIMILAR_INSTRUCTIONS,
            early_goal_concat=None,      # Not used for language conditioning
            shared_goal_encoder=None,    # Not used for language conditioning
            use_proprio=False,
            beta_schedule="cosine",
            diffusion_steps=20,
            action_samples=1,
            repeat_last_step=0,
            learning_rate=3e-4,
            warmup_steps=2000,
            actor_decay_steps=int(2e6),
        )

        # Use the FiLM encoder for language conditioning
        encoder_def = encoders["resnetv1-34-bridge-film"](
            pooling_method="avg",
            add_spatial_coordinates=True,
            act="swish"
        )
        
        rng = jax.random.PRNGKey(42)
        rng, construct_rng = jax.random.split(rng)
        
        # Create the lc_ddpm_bc agent (which is really gc_ddpm_bc with language_conditioned=True)
        agent = agents["gc_ddpm_bc"].create(
            rng=construct_rng,
            observations=example_batch["observations"],
            goals=example_batch["goals"],
            actions=example_batch["actions"],
            encoder_def=encoder_def,
            **agent_kwargs,
        )

        print("Loading checkpoint...") 
        resume_path = os.getenv("LC_POLICY_CHECKPOINT")
        if resume_path is None:
            raise ValueError("LC_POLICY_CHECKPOINT environment variable not set")
        
        # Check if the path points to a directory with checkpoint subdirectories
        # If so, find the actual checkpoint directory (e.g., checkpoint_500000)
        if os.path.isdir(resume_path):
            checkpoint_dirs = [d for d in os.listdir(resume_path) if d.startswith('checkpoint_')]
            if checkpoint_dirs:
                # Use the checkpoint with the highest number
                checkpoint_dirs.sort(key=lambda x: int(x.split('_')[1]))
                resume_path = os.path.join(resume_path, checkpoint_dirs[-1])
                print(f"Using checkpoint: {resume_path}")
            
        restored = orbax.checkpoint.PyTreeCheckpointer().restore(resume_path, item=agent)
        if agent is restored:
            raise FileNotFoundError(f"Cannot load checkpoint from {resume_path}")
        print("Checkpoint successfully loaded")
        agent = restored

        # save the loaded agent
        self.agent = agent
        self.action_statistics = action_metadata

        # Prepare action buffer for temporal ensembling
        self.action_buffer = np.zeros((4, 4, 7))
        self.action_buffer_mask = np.zeros((4, 4), dtype=bool)

    def reset(self):
        self.action_buffer = np.zeros((4, 4, 7))
        self.action_buffer_mask = np.zeros((4, 4), dtype=bool)

    def predict_action(self, image_obs: np.ndarray, similar_goal_images: np.ndarray, language_instruction: str, similar_instructions: list) -> np.ndarray:
        
        # Concatenate instructions as Python list (no TF needed)
        language_with_similar_instructions = [language_instruction] + list(similar_instructions)
        num_similar = similar_goal_images.shape[0]

        # Concatenate observations directly in numpy
        concatenated_obs = np.concatenate([image_obs[np.newaxis, ...], similar_goal_images], axis=0)[np.newaxis]

        # Pad concatenated_obs to have self.NUM_SIMILAR_INSTRUCTIONS + 1 in the middle dimension
        max_num_similar = self.NUM_SIMILAR_INSTRUCTIONS + 1
        if concatenated_obs.shape[1] < max_num_similar:
            padding_shape = (concatenated_obs.shape[0], max_num_similar - concatenated_obs.shape[1]) + concatenated_obs.shape[2:]
            padding = np.zeros(padding_shape, dtype=concatenated_obs.dtype)
            concatenated_obs = np.concatenate([concatenated_obs, padding], axis=1)

        # Create valid mask directly in numpy
        valid_mask = np.ones((1, max_num_similar), dtype=bool)
        valid_mask[0, num_similar + 1:] = False
        
        # Pad language_with_similar_instructions with empty strings BEFORE encoding
        num_instructions = len(language_with_similar_instructions)
        if num_instructions < max_num_similar:
            num_to_pad = max_num_similar - num_instructions
            language_with_similar_instructions = language_with_similar_instructions + [''] * num_to_pad
        
        # Encode all instructions at once (text processor needs TF tensor input, returns numpy)
        enc_flat = self.text_processor.encode(tf.constant(language_with_similar_instructions))
        # Reshape to (1, I, E) where I=max_num_similar, E=embedding_dim
        language_with_similar_instructions_emb = enc_flat.reshape(1, max_num_similar, -1)

        if self.use_attention:
            action, attention_weights = self.agent.sample_actions(
                {"image": concatenated_obs},
                {"language_with_similar": language_with_similar_instructions_emb, "susie_goal_valid_mask": valid_mask}, 
                seed=jax.random.PRNGKey(42), 
                temperature=0.0, 
                return_attention_weights=True,
            )
        else:
            action = self.agent.sample_actions(
                {"image": concatenated_obs},
                {"language_with_similar": language_with_similar_instructions_emb, "susie_goal_valid_mask": valid_mask}, 
                seed=jax.random.PRNGKey(42), 
                temperature=0.0, 
            )
        action = np.array(action.tolist()) # already unbatched in ddpm_bc_agent.sample_actions

        # Shift action buffer for temporal ensembling
        self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
        self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
        self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
        self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
        self.action_buffer_mask = self.action_buffer_mask * np.array([
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
            [True, False, False, False]
        ], dtype=bool)

        # Add to action buffer
        self.action_buffer[0] = action
        self.action_buffer_mask[0] = np.array([True, True, True, True], dtype=bool)
        
        # Ensemble temporally to predict action
        action_prediction = np.sum(
            self.action_buffer[:, 0, :] * self.action_buffer_mask[:, 0:1], axis=0
        ) / np.sum(self.action_buffer_mask[:, 0], axis=0)

        # Make gripper action either -1 or 1
        if action_prediction[-1] < 0:
            action_prediction[-1] = -1
        else:
            action_prediction[-1] = 1

        if self.use_attention:
            return action_prediction, attention_weights

        return action_prediction