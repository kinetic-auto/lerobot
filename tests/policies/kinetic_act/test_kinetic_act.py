# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import einops
import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.model.cartesian_quantities import FramePoseRot6D, FrameWrench
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACT
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.policies.kinetic_act.configuration_kinetic_act import (
    MISSING_MASK_CELL_VALUE,
    MISSING_STAGE_LABEL,
    KineticACTConfig,
)
from lerobot.policies.kinetic_act.modeling_kinetic_act import (
    ATTENTION_MASK_LOGITS_KEY_SUFFIX,
    LAST_DECODER_CROSS_ATTENTION_WEIGHTS_KEY_SUFFIX,
    KineticACT,
    KineticACTPolicy,
)
from lerobot.processor import (
    DepthRangeProcessorStep,
    NormalizerProcessorStep,
    ObservationHistoryProcessorStep,
    RelativeActionsProcessorStep,
    RelativeStateHistoryProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

CHUNK_SIZE = 8
VALID_DEPTH_RANGE_METERS = (0.06, 2.0)
STATE_DIM = 6
ENV_STATE_DIM = 4
ACTION_DIM = 6
STAGE_CLASS_COUNT = 3
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 96
# ResNet downsamples by 32, so the token grid is 2x3 and the mask label (4x6) is pooled onto it.
TOKEN_GRID_SHAPE = (2, 3)
MASK_LABEL_SHAPE = (4, 6)

RGB_CAMERA_KEY = f"{OBS_IMAGES}.front"
DEPTH_CAMERA_KEY = f"{OBS_IMAGES}.depth"
OBJECT_DISTANCE_LABEL_KEY = "observation.object_distance"
STAGE_LABEL_KEY = "observation.stage"
OBJECT_MASK_LABEL_KEY = "observation.object_mask.front"
OBJECT_ATTENTION_OUTPUT_KEY = f"{OBJECT_MASK_LABEL_KEY}{LAST_DECODER_CROSS_ATTENTION_WEIGHTS_KEY_SUFFIX}"
OBJECT_ATTENTION_LOSS_WEIGHT = 0.5
ATTENTION_MASK_LOGITS_KEY = f"{OBJECT_MASK_LABEL_KEY}{ATTENTION_MASK_LOGITS_KEY_SUFFIX}"
STAGE_FEATURE_DIMENSION = 16
# Latent and state tokens plus a 2x3 grid for each of the two cameras.
ENCODER_TOKEN_COUNT = 2 + 2 * TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]

ALL_HEAD_OVERRIDES = {
    "object_distance_label_key": OBJECT_DISTANCE_LABEL_KEY,
    "stage_label_key": STAGE_LABEL_KEY,
    "stage_class_count": STAGE_CLASS_COUNT,
    "object_mask_label_key_per_camera": {RGB_CAMERA_KEY: OBJECT_MASK_LABEL_KEY},
    "use_camera_identity_embedding": True,
}


def make_input_features(camera_keys: tuple[str, ...]) -> dict[str, PolicyFeature]:
    input_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,))}
    for camera_key in camera_keys:
        channel_count = 1 if camera_key == DEPTH_CAMERA_KEY else 3
        input_features[camera_key] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(channel_count, IMAGE_HEIGHT, IMAGE_WIDTH)
        )
    return input_features


def make_config_kwargs(camera_keys: tuple[str, ...]) -> dict:
    return {
        "input_features": make_input_features(camera_keys),
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
        "pretrained_backbone_weights": None,
        "dim_model": 64,
        "dim_feedforward": 128,
        "n_heads": 2,
        "chunk_size": CHUNK_SIZE,
        "n_action_steps": CHUNK_SIZE,
        "n_encoder_layers": 1,
        "n_decoder_layers": 1,
        "n_vae_encoder_layers": 1,
        "device": "cpu",
        "push_to_hub": False,
    }


def make_kinetic_act_config(
    camera_keys: tuple[str, ...] = (RGB_CAMERA_KEY, DEPTH_CAMERA_KEY), **overrides
) -> KineticACTConfig:
    return KineticACTConfig(**{**make_config_kwargs(camera_keys), **overrides})


def make_train_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        OBS_STATE: torch.randn(batch_size, STATE_DIM),
        RGB_CAMERA_KEY: torch.randn(batch_size, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
        DEPTH_CAMERA_KEY: torch.randn(batch_size, 1, IMAGE_HEIGHT, IMAGE_WIDTH),
        ACTION: torch.randn(batch_size, CHUNK_SIZE, ACTION_DIM),
        "action_is_pad": torch.zeros(batch_size, CHUNK_SIZE, dtype=torch.bool),
        OBJECT_DISTANCE_LABEL_KEY: torch.rand(batch_size, CHUNK_SIZE),
        f"{OBJECT_DISTANCE_LABEL_KEY}_is_pad": torch.zeros(batch_size, CHUNK_SIZE, dtype=torch.bool),
        STAGE_LABEL_KEY: torch.randint(0, STAGE_CLASS_COUNT, (batch_size, CHUNK_SIZE)),
        f"{STAGE_LABEL_KEY}_is_pad": torch.zeros(batch_size, CHUNK_SIZE, dtype=torch.bool),
        OBJECT_MASK_LABEL_KEY: torch.randint(0, 2, (batch_size, *MASK_LABEL_SHAPE), dtype=torch.uint8),
    }


def make_inference_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    return {
        OBS_STATE: torch.randn(batch_size, STATE_DIM),
        RGB_CAMERA_KEY: torch.randn(batch_size, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
        DEPTH_CAMERA_KEY: torch.randn(batch_size, 1, IMAGE_HEIGHT, IMAGE_WIDTH),
    }


def parameter_shapes(module: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(parameter.shape) for name, parameter in module.named_parameters()}


def test_default_parameters_match_act():
    act_config = ACTConfig(**make_config_kwargs((RGB_CAMERA_KEY, DEPTH_CAMERA_KEY)))
    kinetic_act = KineticACT(make_kinetic_act_config())

    assert parameter_shapes(kinetic_act) == parameter_shapes(ACT(act_config))


def test_enabled_heads_add_only_their_own_parameters():
    default_shapes = parameter_shapes(KineticACT(make_kinetic_act_config()))
    all_heads_shapes = parameter_shapes(KineticACT(make_kinetic_act_config(**ALL_HEAD_OVERRIDES)))

    added_shapes = {name: shape for name, shape in all_heads_shapes.items() if name not in default_shapes}
    assert added_shapes == {
        "object_distance_head.weight": (1, 64),
        "object_distance_head.bias": (1,),
        "stage_head.weight": (STAGE_CLASS_COUNT, 64),
        "stage_head.bias": (STAGE_CLASS_COUNT,),
        "encoder_camera_identity_embedding.weight": (2, 64),
    }
    assert {name: all_heads_shapes[name] for name in default_shapes} == default_shapes


def test_registration_resolves_config_policy_and_processors():
    config = make_policy_config("kinetic_act", **make_config_kwargs((RGB_CAMERA_KEY, DEPTH_CAMERA_KEY)))

    assert config.type == "kinetic_act"
    assert get_policy_class("kinetic_act") is KineticACTPolicy
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=None)
    assert preprocessor is not None
    assert postprocessor is not None


def test_depth_range_step_is_applied_before_the_normalizer():
    config = make_kinetic_act_config(valid_depth_range_meters=VALID_DEPTH_RANGE_METERS)

    preprocessor, _ = make_pre_post_processors(config, dataset_stats=None)

    step_types = [type(step) for step in preprocessor.steps]
    assert step_types.index(DepthRangeProcessorStep) < step_types.index(NormalizerProcessorStep)
    depth_range_step = next(step for step in preprocessor.steps if isinstance(step, DepthRangeProcessorStep))
    assert (
        depth_range_step.minimum_depth_meters,
        depth_range_step.maximum_depth_meters,
    ) == VALID_DEPTH_RANGE_METERS


def test_depth_range_step_zeroes_invalid_depth_and_keeps_millimeters_in_the_processed_batch():
    config = make_kinetic_act_config(valid_depth_range_meters=VALID_DEPTH_RANGE_METERS)
    preprocessor, _ = make_pre_post_processors(config, dataset_stats=None)
    batch = make_inference_batch()
    depth_millimeters = torch.full((2, 1, IMAGE_HEIGHT, IMAGE_WIDTH), 300.0)
    depth_millimeters[..., 0] = 10000.0
    batch[DEPTH_CAMERA_KEY] = depth_millimeters

    processed = preprocessor(batch)

    assert torch.equal(processed[DEPTH_CAMERA_KEY][..., 0], torch.zeros(2, 1, IMAGE_HEIGHT))
    assert torch.allclose(
        processed[DEPTH_CAMERA_KEY][..., 1:], torch.full((2, 1, IMAGE_HEIGHT, IMAGE_WIDTH - 1), 300.0)
    )


def test_set_dataset_feature_metadata_drops_label_keys_from_inputs():
    config = make_kinetic_act_config(**ALL_HEAD_OVERRIDES)
    config.input_features[OBJECT_DISTANCE_LABEL_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
    config.input_features[STAGE_LABEL_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
    config.input_features[OBJECT_MASK_LABEL_KEY] = PolicyFeature(
        type=FeatureType.STATE, shape=MASK_LABEL_SHAPE
    )
    dataset_features = dict.fromkeys(config.input_features) | {ACTION: None}

    config.set_dataset_feature_metadata(dataset_features)

    assert set(config.input_features) == {OBS_STATE, RGB_CAMERA_KEY, DEPTH_CAMERA_KEY}


def test_set_dataset_feature_metadata_raises_on_missing_label_key():
    config = make_kinetic_act_config(**ALL_HEAD_OVERRIDES)

    with pytest.raises(ValueError, match="observation.stage"):
        config.set_dataset_feature_metadata({OBS_STATE: None, OBJECT_DISTANCE_LABEL_KEY: None})


def test_auxiliary_label_delta_indices_are_chunked():
    pytest.importorskip("datasets")
    from lerobot.datasets.factory import resolve_delta_timestamps

    config = make_kinetic_act_config(**ALL_HEAD_OVERRIDES)
    metadata = SimpleNamespace(
        fps=10,
        features=dict.fromkeys(
            [
                OBS_STATE,
                RGB_CAMERA_KEY,
                OBJECT_DISTANCE_LABEL_KEY,
                STAGE_LABEL_KEY,
                OBJECT_MASK_LABEL_KEY,
                ACTION,
            ]
        ),
    )

    delta_timestamps = resolve_delta_timestamps(config, metadata)

    expected_chunk = [index / 10 for index in range(CHUNK_SIZE)]
    assert delta_timestamps[ACTION] == expected_chunk
    assert delta_timestamps[OBJECT_DISTANCE_LABEL_KEY] == expected_chunk
    assert delta_timestamps[STAGE_LABEL_KEY] == expected_chunk
    assert OBJECT_MASK_LABEL_KEY not in delta_timestamps
    assert OBS_STATE not in delta_timestamps
    assert RGB_CAMERA_KEY not in delta_timestamps


def test_train_step_with_all_heads():
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.train()

    loss, loss_dict = policy(make_train_batch())
    loss.backward()

    assert torch.isfinite(loss)
    assert set(loss_dict) == {
        "l1_loss",
        "kld_loss",
        "object_distance_l1_loss",
        "stage_cross_entropy_loss",
        "stage_accuracy",
    }
    assert all(isinstance(value, float) for value in loss_dict.values())
    for head in (policy.model.object_distance_head, policy.model.stage_head):
        assert head.weight.grad is not None
    assert policy.model.encoder_camera_identity_embedding.weight.grad is not None


def test_auxiliary_output_shapes():
    batch_size = 2
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))

    actions, auxiliary_outputs = policy.predict_action_chunk_with_auxiliary_outputs(
        make_inference_batch(batch_size)
    )

    assert actions.shape == (batch_size, CHUNK_SIZE, ACTION_DIM)
    assert auxiliary_outputs["object_distance"].shape == (batch_size, CHUNK_SIZE)
    assert auxiliary_outputs["stage_logits"].shape == (batch_size, CHUNK_SIZE, STAGE_CLASS_COUNT)
    assert OBJECT_MASK_LABEL_KEY not in auxiliary_outputs


def test_padded_steps_do_not_contribute_to_the_loss():
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.eval()
    batch = make_train_batch()
    padded_step_count = 3
    for pad_key in ("action_is_pad", f"{OBJECT_DISTANCE_LABEL_KEY}_is_pad", f"{STAGE_LABEL_KEY}_is_pad"):
        batch[pad_key][:, -padded_step_count:] = True
    altered_batch = {key: value.clone() for key, value in batch.items()}
    altered_batch[ACTION][:, -padded_step_count:] += 100.0
    altered_batch[OBJECT_DISTANCE_LABEL_KEY][:, -padded_step_count:] += 100.0
    altered_batch[STAGE_LABEL_KEY][:, -padded_step_count:] = (
        altered_batch[STAGE_LABEL_KEY][:, -padded_step_count:] + 1
    ) % STAGE_CLASS_COUNT

    with torch.no_grad():
        loss, loss_dict = policy(batch)
        altered_loss, altered_loss_dict = policy(altered_batch)

    torch.testing.assert_close(loss, altered_loss)
    assert loss_dict == altered_loss_dict


def evaluate_loss_dict(policy: KineticACTPolicy, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    with torch.no_grad():
        _, loss_dict = policy(batch)
    return loss_dict


def test_missing_object_distance_is_left_out_like_padding():
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.eval()
    batch = make_train_batch()
    missing_batch = {key: value.clone() for key, value in batch.items()}
    missing_batch[OBJECT_DISTANCE_LABEL_KEY][0, 3] = float("nan")
    padded_batch = {key: value.clone() for key, value in batch.items()}
    padded_batch[OBJECT_DISTANCE_LABEL_KEY][0, 3] = 5.0
    padded_batch[f"{OBJECT_DISTANCE_LABEL_KEY}_is_pad"][0, 3] = True

    missing_loss = evaluate_loss_dict(policy, missing_batch)["object_distance_l1_loss"]
    padded_loss = evaluate_loss_dict(policy, padded_batch)["object_distance_l1_loss"]

    assert missing_loss == pytest.approx(padded_loss)
    assert torch.isfinite(torch.tensor(missing_loss))


def test_missing_stage_is_left_out_like_padding():
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.eval()
    batch = make_train_batch()
    missing_batch = {key: value.clone() for key, value in batch.items()}
    missing_batch[STAGE_LABEL_KEY][1, 2] = MISSING_STAGE_LABEL
    padded_batch = {key: value.clone() for key, value in batch.items()}
    padded_batch[f"{STAGE_LABEL_KEY}_is_pad"][1, 2] = True

    missing_loss_dict = evaluate_loss_dict(policy, missing_batch)
    padded_loss_dict = evaluate_loss_dict(policy, padded_batch)

    assert missing_loss_dict["stage_cross_entropy_loss"] == pytest.approx(
        padded_loss_dict["stage_cross_entropy_loss"]
    )
    assert missing_loss_dict["stage_accuracy"] == pytest.approx(padded_loss_dict["stage_accuracy"])


V3_OVERRIDES = {
    **ALL_HEAD_OVERRIDES,
    "stage_feature_dimension": STAGE_FEATURE_DIMENSION,
    "object_attention_loss_weight": OBJECT_ATTENTION_LOSS_WEIGHT,
    "use_attention_mask_projection": True,
}


def test_stage_feature_feeds_the_stage_and_object_distance_heads():
    batch_size = 2
    default_shapes = parameter_shapes(KineticACT(make_kinetic_act_config(**ALL_HEAD_OVERRIDES)))
    policy = KineticACTPolicy(
        make_kinetic_act_config(**ALL_HEAD_OVERRIDES, stage_feature_dimension=STAGE_FEATURE_DIMENSION)
    )
    policy.train()
    stage_feature_shapes = parameter_shapes(policy.model)

    batch = make_train_batch(batch_size)
    _, _, auxiliary_outputs = policy.model(policy._add_camera_image_list(batch))
    policy._compute_object_distance_l1_loss(batch, auxiliary_outputs).backward()

    changed_shapes = {
        name: shape for name, shape in stage_feature_shapes.items() if default_shapes.get(name) != shape
    }
    assert changed_shapes == {
        "stage_feature_projection.0.weight": (STAGE_FEATURE_DIMENSION, 64),
        "stage_feature_projection.0.bias": (STAGE_FEATURE_DIMENSION,),
        "object_distance_head.weight": (1, STAGE_FEATURE_DIMENSION),
        "stage_head.weight": (STAGE_CLASS_COUNT, STAGE_FEATURE_DIMENSION),
    }
    assert auxiliary_outputs["object_distance"].shape == (batch_size, CHUNK_SIZE)
    assert auxiliary_outputs["stage_logits"].shape == (batch_size, CHUNK_SIZE, STAGE_CLASS_COUNT)
    stage_feature_gradient = policy.model.stage_feature_projection[0].weight.grad
    assert stage_feature_gradient is not None
    assert stage_feature_gradient.abs().sum() > 0


def test_attention_mask_projection_maps_all_attention_weights_to_the_mask_grid():
    batch_size = 2
    policy = KineticACTPolicy(make_kinetic_act_config(**V3_OVERRIDES))
    policy.train()
    batch = make_train_batch(batch_size)

    loss, loss_dict = policy(batch)
    _, _, auxiliary_outputs = policy.model(policy._add_camera_image_list(batch))
    policy.zero_grad()
    policy._compute_object_attention_mask_loss(batch, auxiliary_outputs).backward()

    token_grid_cell_count = TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]
    projection = policy.model.attention_mask_projections[0]
    assert tuple(projection.weight.shape) == (token_grid_cell_count, CHUNK_SIZE * ENCODER_TOKEN_COUNT)
    assert auxiliary_outputs[ATTENTION_MASK_LOGITS_KEY].shape == (batch_size, *TOKEN_GRID_SHAPE)
    assert OBJECT_ATTENTION_OUTPUT_KEY not in auxiliary_outputs
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.tensor(loss_dict["object_attention_loss"]))
    assert projection.weight.grad.abs().sum() > 0
    cross_attention_gradient = policy.model.decoder.layers[-1].multihead_attn.in_proj_weight.grad
    assert cross_attention_gradient is not None
    assert cross_attention_gradient.abs().sum() > 0


def test_attention_mask_projection_is_off_by_default():
    model = KineticACT(
        make_kinetic_act_config(
            **ALL_HEAD_OVERRIDES, object_attention_loss_weight=OBJECT_ATTENTION_LOSS_WEIGHT
        )
    )

    assert not any(name.startswith("attention_mask_projections") for name in parameter_shapes(model))


def test_missing_object_mask_sample_is_left_out_of_the_attention_mask_loss():
    policy = KineticACTPolicy(make_kinetic_act_config(**V3_OVERRIDES))
    policy.eval()
    batch = make_train_batch(batch_size=2)
    batch[OBJECT_MASK_LABEL_KEY][0] = MISSING_MASK_CELL_VALUE
    only_valid_sample = {key: value[1:2].clone() for key, value in batch.items()}

    loss_with_missing_sample = evaluate_loss_dict(policy, batch)["object_attention_loss"]
    loss_of_valid_sample = evaluate_loss_dict(policy, only_valid_sample)["object_attention_loss"]

    assert loss_with_missing_sample == pytest.approx(loss_of_valid_sample, abs=1e-5)


def test_all_object_masks_missing_gives_zero_attention_mask_loss():
    policy = KineticACTPolicy(make_kinetic_act_config(**V3_OVERRIDES))
    policy.eval()
    batch = make_train_batch()
    batch[OBJECT_MASK_LABEL_KEY][:] = MISSING_MASK_CELL_VALUE

    loss_dict = evaluate_loss_dict(policy, batch)

    assert loss_dict["object_attention_loss"] == 0.0


def test_save_and_load_round_trip_with_stage_feature_and_attention_mask_projection(tmp_path):
    policy = KineticACTPolicy(make_kinetic_act_config(**V3_OVERRIDES))
    policy.save_pretrained(tmp_path)

    loaded_policy = KineticACTPolicy.from_pretrained(tmp_path)

    assert loaded_policy.config.stage_feature_dimension == STAGE_FEATURE_DIMENSION
    assert loaded_policy.config.use_attention_mask_projection
    # Stored configs keep the unused object mask loss weight.
    assert loaded_policy.config.object_mask_loss_weight == 1.0
    original_state = policy.state_dict()
    assert set(loaded_policy.state_dict()) == set(original_state)
    for name, value in loaded_policy.state_dict().items():
        torch.testing.assert_close(value, original_state[name])


def make_object_attention_policy() -> KineticACTPolicy:
    return KineticACTPolicy(
        make_kinetic_act_config(
            **ALL_HEAD_OVERRIDES, object_attention_loss_weight=OBJECT_ATTENTION_LOSS_WEIGHT
        )
    )


def test_object_attention_loss_is_off_by_default():
    default_policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    attention_policy = make_object_attention_policy()

    loss_dict = evaluate_loss_dict(default_policy, make_train_batch())
    _, auxiliary_outputs = default_policy.predict_action_chunk_with_auxiliary_outputs(make_inference_batch())

    assert "object_attention_loss" not in loss_dict
    assert OBJECT_ATTENTION_OUTPUT_KEY not in auxiliary_outputs
    assert parameter_shapes(attention_policy) == parameter_shapes(default_policy)


def test_object_attention_loss_trains_the_last_decoder_cross_attention():
    batch_size = 2
    policy = make_object_attention_policy()
    policy.train()
    batch = make_train_batch(batch_size)
    batch[OBJECT_MASK_LABEL_KEY][0] = MISSING_MASK_CELL_VALUE

    loss, loss_dict = policy(batch)
    _, (_, _), auxiliary_outputs = policy.model(policy._add_camera_image_list(batch))
    policy.zero_grad()
    policy._compute_object_attention_loss(batch, auxiliary_outputs).backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(torch.tensor(loss_dict["object_attention_loss"]))
    assert auxiliary_outputs[OBJECT_ATTENTION_OUTPUT_KEY].shape == (batch_size, CHUNK_SIZE, *TOKEN_GRID_SHAPE)
    cross_attention_gradient = policy.model.decoder.layers[-1].multihead_attn.in_proj_weight.grad
    assert cross_attention_gradient is not None
    assert torch.isfinite(cross_attention_gradient).all()
    assert cross_attention_gradient.abs().sum() > 0


def make_object_attention_inputs(batch_size: int = 2) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    # Object in the top-left 2x2 label cells, pooled onto token (0, 0).
    object_mask = torch.zeros(batch_size, *MASK_LABEL_SHAPE, dtype=torch.uint8)
    object_mask[:, :2, :2] = 1
    batch = {
        OBJECT_MASK_LABEL_KEY: object_mask,
        "action_is_pad": torch.zeros(batch_size, CHUNK_SIZE, dtype=torch.bool),
    }
    attention_on_object = torch.zeros(batch_size, CHUNK_SIZE, *TOKEN_GRID_SHAPE)
    attention_on_object[..., 0, 0] = 1.0
    return batch, attention_on_object


def test_object_attention_loss_is_lower_when_attention_is_on_the_object():
    policy = make_object_attention_policy()
    batch, attention_on_object = make_object_attention_inputs()
    token_count = TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]
    uniform_attention = torch.full_like(attention_on_object, 1.0 / token_count)

    loss_on_object = policy._compute_object_attention_loss(
        batch, {OBJECT_ATTENTION_OUTPUT_KEY: attention_on_object}
    )
    uniform_loss = policy._compute_object_attention_loss(
        batch, {OBJECT_ATTENTION_OUTPUT_KEY: uniform_attention}
    )

    assert loss_on_object.item() == pytest.approx(0.0, abs=1e-5)
    assert uniform_loss.item() == pytest.approx(torch.log(torch.tensor(float(token_count))).item(), abs=1e-5)


def test_object_attention_loss_leaves_out_padded_steps():
    policy = make_object_attention_policy()
    batch, attention = make_object_attention_inputs()
    padded_step_count = 3
    batch["action_is_pad"][:, -padded_step_count:] = True
    attention[:, -padded_step_count:] = 0.0
    attention[:, -padded_step_count:, -1, -1] = 1.0

    loss = policy._compute_object_attention_loss(batch, {OBJECT_ATTENTION_OUTPUT_KEY: attention})

    assert loss.item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("unusable_mask_value", [MISSING_MASK_CELL_VALUE, 0])
def test_object_attention_loss_leaves_out_samples_without_an_object(unusable_mask_value):
    policy = make_object_attention_policy()
    batch, attention = make_object_attention_inputs()
    batch[OBJECT_MASK_LABEL_KEY][0] = unusable_mask_value
    attention[0] = 0.0
    attention[0, :, -1, -1] = 1.0

    loss = policy._compute_object_attention_loss(batch, {OBJECT_ATTENTION_OUTPUT_KEY: attention})

    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_all_object_masks_missing_gives_zero_object_attention_loss():
    policy = make_object_attention_policy()
    batch, attention = make_object_attention_inputs()
    batch[OBJECT_MASK_LABEL_KEY][:] = MISSING_MASK_CELL_VALUE

    loss = policy._compute_object_attention_loss(batch, {OBJECT_ATTENTION_OUTPUT_KEY: attention})

    assert loss.item() == 0.0


def test_missing_labels_give_finite_gradients():
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.train()
    batch = make_train_batch()
    batch[OBJECT_DISTANCE_LABEL_KEY][0, :] = float("nan")
    batch[STAGE_LABEL_KEY][1, :4] = MISSING_STAGE_LABEL
    batch[OBJECT_MASK_LABEL_KEY][0] = MISSING_MASK_CELL_VALUE

    loss, _ = policy(batch)
    loss.backward()

    assert torch.isfinite(loss)
    gradients = [parameter.grad for parameter in policy.parameters() if parameter.grad is not None]
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_single_channel_camera_only():
    config = make_kinetic_act_config(camera_keys=(DEPTH_CAMERA_KEY,))
    policy = KineticACTPolicy(config)
    batch = make_inference_batch()
    del batch[RGB_CAMERA_KEY]

    actions = policy.predict_action_chunk(batch)

    assert policy.model.single_channel_camera_keys == {DEPTH_CAMERA_KEY}
    assert actions.shape == (2, CHUNK_SIZE, ACTION_DIM)
    assert torch.isfinite(actions).all()


def test_select_action_returns_one_action_per_batch_element():
    batch_size = 2
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.reset()

    action = policy.select_action(make_inference_batch(batch_size))

    assert action.shape == (batch_size, ACTION_DIM)


def test_temporal_ensembling_returns_one_action_per_step():
    batch_size = 2
    policy = KineticACTPolicy(
        make_kinetic_act_config(temporal_ensemble_coeff=0.01, n_action_steps=1, **ALL_HEAD_OVERRIDES)
    )
    policy.reset()

    first_action = policy.select_action(make_inference_batch(batch_size))
    second_action = policy.select_action(make_inference_batch(batch_size))

    assert first_action.shape == (batch_size, ACTION_DIM)
    assert second_action.shape == (batch_size, ACTION_DIM)


def test_save_and_load_round_trip(tmp_path):
    policy = KineticACTPolicy(make_kinetic_act_config(**ALL_HEAD_OVERRIDES))
    policy.save_pretrained(tmp_path)

    loaded_policy = KineticACTPolicy.from_pretrained(tmp_path)

    assert isinstance(loaded_policy.config, KineticACTConfig)
    assert loaded_policy.config.object_mask_label_key_per_camera == {RGB_CAMERA_KEY: OBJECT_MASK_LABEL_KEY}
    original_state = policy.state_dict()
    for name, value in loaded_policy.state_dict().items():
        torch.testing.assert_close(value, original_state[name])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"stage_label_key": STAGE_LABEL_KEY, "stage_class_count": 1}, "stage_class_count"),
        (
            {
                "object_mask_label_key_per_camera": {
                    "observation.images.missing": "observation.object_mask.missing"
                }
            },
            "not image input",
        ),
        ({"object_distance_loss_weight": -1.0}, "object_distance_loss_weight"),
        ({"stage_loss_weight": -0.1}, "stage_loss_weight"),
        ({"stage_label_key": STAGE_LABEL_KEY, "stage_feature_dimension": 0}, "stage_feature_dimension"),
        ({"stage_feature_dimension": STAGE_FEATURE_DIMENSION}, "needs the stage head"),
        (
            {
                "object_mask_label_key_per_camera": {RGB_CAMERA_KEY: OBJECT_MASK_LABEL_KEY},
                "use_attention_mask_projection": True,
            },
            "needs the object attention loss",
        ),
        ({"object_mask_positive_class_weight": 0.0}, "object_mask_positive_class_weight"),
        (
            {
                "object_mask_label_key_per_camera": {RGB_CAMERA_KEY: OBJECT_MASK_LABEL_KEY},
                "object_attention_loss_weight": -1.0,
            },
            "object_attention_loss_weight",
        ),
        ({"object_attention_loss_weight": OBJECT_ATTENTION_LOSS_WEIGHT}, "needs the object mask labels"),
        ({"object_distance_label_key": "object_distance"}, "must start with 'observation.'"),
        ({"stage_label_key": OBS_STATE}, "must start with 'observation.'"),
        ({"stage_label_key": f"{OBS_IMAGES}.stage"}, "must start with 'observation.'"),
        (
            {"object_distance_label_key": STAGE_LABEL_KEY, "stage_label_key": STAGE_LABEL_KEY},
            "must be distinct",
        ),
    ],
)
def test_validate_features_rejects_invalid_values(overrides, message):
    config = make_kinetic_act_config(**overrides)

    with pytest.raises(ValueError, match=message):
        config.validate_features()


HISTORY_LENGTH = 2
HISTORY_OVERRIDES = {"state_history_length": HISTORY_LENGTH, "image_history_length": HISTORY_LENGTH}


def make_history_batch(batch_size: int = 2) -> dict[str, torch.Tensor]:
    batch = make_train_batch(batch_size)
    batch[OBS_STATE] = torch.randn(batch_size, HISTORY_LENGTH, STATE_DIM)
    batch[RGB_CAMERA_KEY] = torch.randn(batch_size, HISTORY_LENGTH, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    batch[DEPTH_CAMERA_KEY] = torch.randn(batch_size, HISTORY_LENGTH, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    return batch


def test_history_delta_indices_end_at_the_current_step():
    config = make_kinetic_act_config(
        state_history_length=3, image_history_length=2, observation_history_stride=4
    )
    assert config.state_observation_delta_indices == [-8, -4, 0]
    assert config.image_observation_delta_indices == [-4, 0]
    assert make_kinetic_act_config().state_observation_delta_indices is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"state_history_length": 0}, "state_history_length"),
        ({"observation_history_stride": 0}, "observation_history_stride"),
        ({"use_relative_state_history": True}, "state_history_length"),
        ({"use_se3_relative_pose": True}, "use_relative_actions"),
        (
            {
                "use_se3_relative_pose": True,
                "use_relative_actions": True,
                "relative_action_mode": "sequential",
            },
            "obs_t",
        ),
    ],
)
def test_history_and_relative_pose_settings_are_validated(overrides, message):
    with pytest.raises(ValueError, match=message):
        make_kinetic_act_config(**overrides)


def test_train_step_with_observation_history():
    policy = KineticACTPolicy(make_kinetic_act_config(**HISTORY_OVERRIDES, **ALL_HEAD_OVERRIDES))
    policy.train()

    loss, _ = policy(make_history_batch())
    loss.backward()

    assert torch.isfinite(loss)
    assert policy.model.encoder_history_step_embedding.weight.grad is not None
    assert tuple(policy.model.encoder_1d_feature_pos_embed.weight.shape) == (1 + HISTORY_LENGTH, 64)


def test_select_action_with_observation_history_returns_one_action_per_batch_element():
    batch_size = 2
    policy = KineticACTPolicy(make_kinetic_act_config(**HISTORY_OVERRIDES))
    policy.reset()
    batch = make_history_batch(batch_size)
    inference_batch = {key: batch[key] for key in (OBS_STATE, RGB_CAMERA_KEY, DEPTH_CAMERA_KEY)}

    action = policy.select_action(inference_batch)

    assert action.shape == (batch_size, ACTION_DIM)


def test_object_mask_tokens_are_the_current_step_of_the_camera():
    policy = KineticACTPolicy(make_kinetic_act_config(**HISTORY_OVERRIDES, **ALL_HEAD_OVERRIDES))
    batch = policy._add_camera_image_list(make_history_batch())
    latent_sample = torch.zeros(2, policy.config.latent_dim)

    encoder_tokens, _, token_slice_per_camera, _ = policy.model._build_encoder_inputs(batch, latent_sample)

    grid_token_count = TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]
    first_camera_token_index = 1 + HISTORY_LENGTH
    current_step_first_token_index = first_camera_token_index + grid_token_count
    assert token_slice_per_camera[RGB_CAMERA_KEY] == slice(
        current_step_first_token_index, current_step_first_token_index + grid_token_count
    )
    assert encoder_tokens.shape[0] == 1 + HISTORY_LENGTH + 2 * HISTORY_LENGTH * grid_token_count


@pytest.mark.parametrize("history_overrides", [{}, HISTORY_OVERRIDES])
def test_encoder_inputs_are_the_whole_blocks_in_token_order(history_overrides):
    batch_size = 2
    history_length = history_overrides.get("state_history_length", 1)
    policy = KineticACTPolicy(make_kinetic_act_config(**history_overrides)).eval()
    policy_network = policy.model
    batch = make_history_batch(batch_size) if history_overrides else make_inference_batch(batch_size)
    batch = policy._add_camera_image_list(batch)
    latent_sample = torch.randn(batch_size, policy.config.latent_dim)

    with torch.no_grad():
        encoder_tokens, encoder_position_embedding, _, _ = policy_network._build_encoder_inputs(
            batch, latent_sample
        )

        # Expected blocks: latent, state history oldest first, then the first camera's history.
        latent_token = policy_network.encoder_latent_input_proj(latent_sample)
        state_history = batch[OBS_STATE].reshape(batch_size, history_length, STATE_DIM)
        state_tokens = [
            policy_network.encoder_robot_state_input_proj(state_history[:, step])
            for step in range(history_length)
        ]
        first_camera_images = batch[OBS_IMAGES][0].reshape(
            batch_size * history_length, 3, IMAGE_HEIGHT, IMAGE_WIDTH
        )
        first_camera_features = policy_network.encoder_img_feat_input_proj(
            policy_network.backbone(first_camera_images)["feature_map"]
        )
        first_camera_tokens = einops.rearrange(
            first_camera_features, "(b t) c h w -> (t h w) b c", t=history_length
        )

    grid_token_count = TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]
    camera_token_count = history_length * grid_token_count
    first_camera_token_index = 1 + history_length
    encoder_token_count = first_camera_token_index + 2 * camera_token_count
    torch.testing.assert_close(encoder_tokens[0], latent_token)
    for step, state_token in enumerate(state_tokens):
        torch.testing.assert_close(encoder_tokens[1 + step], state_token)
    torch.testing.assert_close(
        encoder_tokens[first_camera_token_index : first_camera_token_index + camera_token_count],
        first_camera_tokens,
    )
    torch.testing.assert_close(
        encoder_position_embedding[:first_camera_token_index],
        policy_network.encoder_1d_feature_pos_embed.weight.unsqueeze(1),
    )
    assert tuple(encoder_tokens.shape) == (encoder_token_count, batch_size, policy.config.dim_model)
    assert tuple(encoder_position_embedding.shape) == (encoder_token_count, 1, policy.config.dim_model)


def test_environment_state_is_one_encoder_token_after_the_robot_state():
    batch_size = 2
    input_features = {
        **make_input_features((RGB_CAMERA_KEY, DEPTH_CAMERA_KEY)),
        OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(ENV_STATE_DIM,)),
    }
    policy = KineticACTPolicy(make_kinetic_act_config(input_features=input_features)).eval()
    batch = make_inference_batch(batch_size)
    batch[OBS_ENV_STATE] = torch.randn(batch_size, ENV_STATE_DIM)
    batch = policy._add_camera_image_list(batch)
    latent_sample = torch.randn(batch_size, policy.config.latent_dim)

    with torch.no_grad():
        encoder_tokens, encoder_position_embedding, token_slice_per_camera, _ = (
            policy.model._build_encoder_inputs(batch, latent_sample)
        )
        environment_state_token = policy.model.encoder_env_state_input_proj(batch[OBS_ENV_STATE])

    # Latent, robot state and environment state come before the cameras.
    grid_token_count = TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]
    first_camera_token_index = 3
    torch.testing.assert_close(encoder_tokens[2], environment_state_token)
    assert token_slice_per_camera[RGB_CAMERA_KEY] == slice(
        first_camera_token_index, first_camera_token_index + grid_token_count
    )
    assert encoder_tokens.shape[0] == first_camera_token_index + 2 * grid_token_count
    assert encoder_position_embedding.shape[0] == encoder_tokens.shape[0]


def test_attention_mask_projection_counts_the_history_tokens():
    policy = KineticACTPolicy(make_kinetic_act_config(**HISTORY_OVERRIDES, **V3_OVERRIDES))
    grid_token_count = TOKEN_GRID_SHAPE[0] * TOKEN_GRID_SHAPE[1]
    encoder_token_count = 1 + HISTORY_LENGTH + 2 * HISTORY_LENGTH * grid_token_count

    projection = policy.model.attention_mask_projections[0]

    assert tuple(projection.weight.shape) == (grid_token_count, CHUNK_SIZE * encoder_token_count)


def test_history_length_mismatch_names_the_input():
    policy = KineticACTPolicy(make_kinetic_act_config(**HISTORY_OVERRIDES))
    policy.reset()

    with pytest.raises(ValueError, match=OBS_STATE):
        policy.select_action(make_inference_batch())


def test_preprocessor_orders_history_and_relative_steps():
    pose_and_gripper_names = [*FramePoseRot6D.feature_names(), "gripper.position.x"]
    config = make_kinetic_act_config(
        **HISTORY_OVERRIDES,
        use_relative_actions=True,
        use_relative_state_history=True,
        use_se3_relative_pose=True,
        relative_exclude_joints=["force", "torque"],
        action_feature_names=pose_and_gripper_names,
        state_feature_names=[*pose_and_gripper_names, *FrameWrench.feature_names()],
    )

    preprocessor, _ = make_pre_post_processors(config, dataset_stats=None)

    step_types = [type(step) for step in preprocessor.steps]
    history_index = step_types.index(ObservationHistoryProcessorStep)
    relative_actions_index = step_types.index(RelativeActionsProcessorStep)
    relative_state_index = step_types.index(RelativeStateHistoryProcessorStep)
    assert (
        history_index
        < relative_actions_index
        < relative_state_index
        < step_types.index(NormalizerProcessorStep)
    )
    relative_actions_step = preprocessor.steps[relative_actions_index]
    assert relative_actions_step.current_state_index == -1
    assert relative_actions_step.use_se3_relative_pose
