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
"""KineticACT policy.

Extends ACT (https://huggingface.co/papers/2304.13705) with depth cameras and per-timestep object distance,
stage and object mask heads.
"""

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACT, ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from .configuration_kinetic_act import MISSING_MASK_CELL_VALUE, KineticACTConfig

LAST_DECODER_CROSS_ATTENTION_WEIGHTS_KEY_SUFFIX = ".last_decoder_cross_attention_weights"
ATTENTION_MASK_LOGITS_KEY_SUFFIX = ".attention_mask_logits"
OBJECT_ATTENTION_LOSS_EPSILON = 1e-6
STATE_DIMENSIONS_WITHOUT_HISTORY = 2
IMAGE_DIMENSIONS_WITHOUT_HISTORY = 4


class KineticACTPolicy(ACTPolicy):
    config_class = KineticACTConfig
    name = "kinetic_act"

    def __init__(self, config: KineticACTConfig, **kwargs):
        # ACTPolicy.__init__ hard-codes self.model to `ACT`.
        # So skip super().__init__ and call PreTrainedPolicy.__init__ directly to build `KineticACT`.
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config

        self.model = KineticACT(config)

        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)

        self.reset()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        batch = self._add_camera_image_list(batch)

        predicted_actions, (latent_mean, latent_log_variance), auxiliary_outputs = self.model(batch)

        action_l1_loss = self._compute_action_l1_loss(batch, predicted_actions)
        loss = action_l1_loss
        loss_dict = {"l1_loss": action_l1_loss.item()}

        if self.config.use_vae and latent_log_variance is not None:
            latent_kl_divergence_loss = self._compute_latent_kl_divergence_loss(
                latent_mean, latent_log_variance
            )
            loss = loss + latent_kl_divergence_loss * self.config.kl_weight
            loss_dict["kld_loss"] = latent_kl_divergence_loss.item()

        if self.config.object_distance_label_key is not None:
            object_distance_l1_loss = self._compute_object_distance_l1_loss(batch, auxiliary_outputs)
            loss = loss + object_distance_l1_loss * self.config.object_distance_loss_weight
            loss_dict["object_distance_l1_loss"] = object_distance_l1_loss.item()

        if self.config.stage_label_key is not None:
            stage_cross_entropy_loss = self._compute_stage_cross_entropy_loss(batch, auxiliary_outputs)
            loss = loss + stage_cross_entropy_loss * self.config.stage_loss_weight
            loss_dict["stage_cross_entropy_loss"] = stage_cross_entropy_loss.item()
            loss_dict["stage_accuracy"] = self._compute_stage_accuracy(batch, auxiliary_outputs)

        if self.config.object_attention_loss_weight > 0:
            if self.config.use_attention_mask_projection:
                object_attention_loss = self._compute_object_attention_mask_loss(batch, auxiliary_outputs)
            else:
                object_attention_loss = self._compute_object_attention_loss(batch, auxiliary_outputs)
            loss = loss + object_attention_loss * self.config.object_attention_loss_weight
            loss_dict["object_attention_loss"] = object_attention_loss.item()

        return loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk_with_auxiliary_outputs(
        self, batch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        self.eval()

        batch = self._add_camera_image_list(batch)

        actions, _, auxiliary_outputs = self.model(batch)
        return actions, auxiliary_outputs

    def _add_camera_image_list(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Add the camera images as a list to the batch.

        Args:
            batch (dict[str, Tensor]): Training batch.

        Returns:
            dict[str, Tensor]: Batch with the camera image list.
        """
        if not self.config.image_features:
            return batch

        batch = dict(batch)  # shallow copy so that adding a key doesn't modify the original
        batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        return batch

    def _compute_action_l1_loss(self, batch: dict[str, Tensor], predicted_actions: Tensor) -> Tensor:
        """Compute the action L1 loss.

        Args:
            batch (dict[str, Tensor]): Training batch.
            predicted_actions (Tensor): Predicted actions.

        Returns:
            Tensor: L1 loss.
        """
        absolute_error = F.l1_loss(batch[ACTION], predicted_actions, reduction="none")
        valid_mask = ~batch["action_is_pad"].unsqueeze(-1)
        valid_element_count = valid_mask.sum() * absolute_error.shape[-1]
        return (absolute_error * valid_mask).sum() / valid_element_count.clamp_min(1)

    def _compute_latent_kl_divergence_loss(self, latent_mean: Tensor, latent_log_variance: Tensor) -> Tensor:
        """Compute the latent KL divergence loss.

        Args:
            latent_mean (Tensor): Latent mean.
            latent_log_variance (Tensor): Latent log variance.

        Returns:
            Tensor: KL divergence loss.
        """
        # Calculate Dₖₗ(latent_pdf || standard_normal). Note: After computing the KL-divergence for
        # each dimension independently, we sum over the latent dimension to get the total
        # KL-divergence per batch element, then take the mean over the batch.
        # (See App. B of https://huggingface.co/papers/1312.6114 for more details).
        return (
            (-0.5 * (1 + latent_log_variance - latent_mean.pow(2) - latent_log_variance.exp())).sum(-1).mean()
        )

    def _compute_object_distance_l1_loss(
        self, batch: dict[str, Tensor], auxiliary_outputs: dict[str, Tensor]
    ) -> Tensor:
        """Compute the object distance L1 loss.

        Args:
            batch (dict[str, Tensor]): Training batch.
            auxiliary_outputs (dict[str, Tensor]): Auxiliary outputs.

        Returns:
            Tensor: L1 loss.
        """
        object_distance_label_key = self.config.object_distance_label_key
        predicted_distance = auxiliary_outputs["object_distance"]
        target_distance = (
            batch[object_distance_label_key].to(predicted_distance.dtype).reshape(predicted_distance.shape)
        )
        is_missing = torch.isnan(target_distance)
        absolute_error = F.l1_loss(
            input=predicted_distance, target=target_distance.nan_to_num(0.0), reduction="none"
        )

        is_excluded = batch[f"{object_distance_label_key}_is_pad"] | is_missing
        return self._average_over_valid_steps(absolute_error, is_excluded)

    def _compute_stage_cross_entropy_loss(
        self, batch: dict[str, Tensor], auxiliary_outputs: dict[str, Tensor]
    ) -> Tensor:
        """Compute the stage cross-entropy loss.

        Args:
            batch (dict[str, Tensor]): Training batch.
            auxiliary_outputs (dict[str, Tensor]): Auxiliary outputs.

        Returns:
            Tensor: Cross-entropy loss.
        """
        stage_logits = auxiliary_outputs["stage_logits"]
        target_stage = self._get_stage_labels(batch, stage_logits)
        per_step_cross_entropy = F.cross_entropy(
            stage_logits.flatten(0, 1), target_stage.clamp_min(0).flatten(), reduction="none"
        ).reshape(target_stage.shape)

        is_excluded = self._get_excluded_stage_steps(batch, target_stage)
        return self._average_over_valid_steps(per_step_cross_entropy, is_excluded)

    @torch.no_grad()
    def _compute_stage_accuracy(
        self, batch: dict[str, Tensor], auxiliary_outputs: dict[str, Tensor]
    ) -> float:
        """Compute the stage accuracy.

        Args:
            batch (dict[str, Tensor]): Training batch.
            auxiliary_outputs (dict[str, Tensor]): Auxiliary outputs.

        Returns:
            float: Accuracy.
        """
        stage_logits = auxiliary_outputs["stage_logits"]
        target_stage = self._get_stage_labels(batch, stage_logits)
        is_prediction_correct = (stage_logits.argmax(dim=-1) == target_stage).float()

        is_excluded = self._get_excluded_stage_steps(batch, target_stage)
        return self._average_over_valid_steps(is_prediction_correct, is_excluded).item()

    def _get_stage_labels(self, batch: dict[str, Tensor], stage_logits: Tensor) -> Tensor:
        """Get the stage labels as class indices.

        Args:
            batch (dict[str, Tensor]): Training batch.
            stage_logits (Tensor): Stage logits.

        Returns:
            Tensor: Stage labels.
        """
        return batch[self.config.stage_label_key].reshape(stage_logits.shape[:2]).long()

    def _get_excluded_stage_steps(self, batch: dict[str, Tensor], target_stage: Tensor) -> Tensor:
        """Get the stage steps to leave out of the loss, the padded and the missing ones.

        Args:
            batch (dict[str, Tensor]): Training batch.
            target_stage (Tensor): Stage labels.

        Returns:
            Tensor: Mask of the excluded steps.
        """
        return batch[f"{self.config.stage_label_key}_is_pad"] | (target_stage < 0)

    def _compute_object_attention_loss(
        self, batch: dict[str, Tensor], auxiliary_outputs: dict[str, Tensor]
    ) -> Tensor:
        """Compute the object attention loss.

        Args:
            batch (dict[str, Tensor]): Training batch.
            auxiliary_outputs (dict[str, Tensor]): Auxiliary outputs.

        Returns:
            Tensor: Object attention loss.
        """
        per_camera_losses = []
        camera_has_valid_step = []
        for mask_label_key in self.config.object_mask_label_key_per_camera.values():
            camera_attention = auxiliary_outputs[
                f"{mask_label_key}{LAST_DECODER_CROSS_ATTENTION_WEIGHTS_KEY_SUFFIX}"
            ].float()
            target_mask, is_missing = self._pool_object_mask_to_token_grid(
                batch, mask_label_key, camera_attention.shape[-2:]
            )
            attention_on_object = (camera_attention * target_mask.unsqueeze(1)).sum(dim=(-2, -1))
            total_camera_attention = camera_attention.sum(dim=(-2, -1)).clamp_min(
                OBJECT_ATTENTION_LOSS_EPSILON
            )
            attention_share_on_object = attention_on_object / total_camera_attention
            per_step_loss = -torch.log(attention_share_on_object + OBJECT_ATTENTION_LOSS_EPSILON)

            # Skip samples whose mask has no object cell.
            sample_has_no_object = target_mask.flatten(1).sum(dim=1) == 0
            is_excluded = batch["action_is_pad"] | (is_missing | sample_has_no_object).unsqueeze(1)
            per_camera_losses.append(self._average_over_valid_steps(per_step_loss, is_excluded))
            camera_has_valid_step.append(~is_excluded.all())

        valid_camera_count = torch.stack(camera_has_valid_step).sum().clamp_min(1)
        return torch.stack(per_camera_losses).sum() / valid_camera_count

    def _compute_object_attention_mask_loss(
        self, batch: dict[str, Tensor], auxiliary_outputs: dict[str, Tensor]
    ) -> Tensor:
        """Compute the binary cross-entropy of the attention mask logits.

        Args:
            batch (dict[str, Tensor]): Training batch.
            auxiliary_outputs (dict[str, Tensor]): Auxiliary outputs.

        Returns:
            Tensor: Object attention loss.
        """
        per_camera_losses = []
        camera_has_valid_sample = []
        for mask_label_key in self.config.object_mask_label_key_per_camera.values():
            mask_logits = auxiliary_outputs[f"{mask_label_key}{ATTENTION_MASK_LOGITS_KEY_SUFFIX}"].float()
            positive_class_weight = mask_logits.new_tensor(self.config.object_mask_positive_class_weight)
            target_mask, is_missing = self._pool_object_mask_to_token_grid(
                batch, mask_label_key, mask_logits.shape[-2:]
            )
            per_cell_loss = F.binary_cross_entropy_with_logits(
                mask_logits, target_mask, pos_weight=positive_class_weight, reduction="none"
            )
            per_camera_losses.append(
                self._average_over_valid_steps(per_cell_loss.mean(dim=(1, 2)), is_missing)
            )
            camera_has_valid_sample.append(~is_missing.all())

        valid_camera_count = torch.stack(camera_has_valid_sample).sum().clamp_min(1)
        return torch.stack(per_camera_losses).sum() / valid_camera_count

    @staticmethod
    def _pool_object_mask_to_token_grid(
        batch: dict[str, Tensor], mask_label_key: str, token_grid_shape: tuple[int, int]
    ) -> tuple[Tensor, Tensor]:
        """Pool the object mask label onto the camera token grid.

        Args:
            batch (dict[str, Tensor]): Training batch.
            mask_label_key (str): Dataset key of the object mask label.
            token_grid_shape (tuple[int, int]): Token grid height and width.

        Returns:
            tuple[Tensor, Tensor]: Pooled object mask and missing-label mask.
        """
        mask_labels = batch[mask_label_key]
        is_missing = (mask_labels == MISSING_MASK_CELL_VALUE).flatten(1).any(dim=1)
        target_mask = F.adaptive_avg_pool2d(
            mask_labels.masked_fill(is_missing[:, None, None], 0).float().unsqueeze(1),
            token_grid_shape,
        ).squeeze(1)
        return target_mask, is_missing

    @staticmethod
    def _average_over_valid_steps(values: Tensor, is_excluded: Tensor) -> Tensor:
        """Average the values over the steps that are not excluded.

        Args:
            values (Tensor): Per-step values.
            is_excluded (Tensor): Mask of the steps to leave out.

        Returns:
            Tensor: Mean value.
        """
        valid_mask = ~is_excluded
        return (values * valid_mask).sum() / valid_mask.sum().clamp_min(1)


class KineticACT(ACT):
    def __init__(self, config: KineticACTConfig):
        super().__init__(config)

        head_input_dimension = config.dim_model
        if config.stage_feature_dimension is not None:
            # Shared by the stage and object distance heads.
            self.stage_feature_projection = nn.Sequential(
                nn.Linear(config.dim_model, config.stage_feature_dimension), nn.ReLU()
            )
            head_input_dimension = config.stage_feature_dimension
        if config.object_distance_label_key is not None:
            self.object_distance_head = nn.Linear(head_input_dimension, 1)
        if config.stage_label_key is not None:
            self.stage_head = nn.Linear(head_input_dimension, config.stage_class_count)

        self.camera_keys = list(config.image_features)
        self.single_channel_camera_keys = {
            camera_key for camera_key, feature in config.image_features.items() if feature.shape[0] == 1
        }
        if config.use_camera_identity_embedding:
            self.encoder_camera_identity_embedding = nn.Embedding(len(self.camera_keys), config.dim_model)

        # One encoder token per state history step: [latent, state steps oldest to current, environment state].
        if config.robot_state_feature and config.state_history_length > 1:
            one_dimensional_token_count = (
                1 + config.state_history_length + (1 if config.env_state_feature else 0)
            )
            self.encoder_1d_feature_pos_embed = nn.Embedding(one_dimensional_token_count, config.dim_model)
        if config.image_history_length > 1:
            self.encoder_history_step_embedding = nn.Embedding(config.image_history_length, config.dim_model)

        # Add a hook to record cross-attention weights during forward pass for object-attention loss.
        self.last_decoder_cross_attention_weights: Tensor | None = None
        if config.object_attention_loss_weight > 0:
            self.decoder.layers[-1].multihead_attn.register_forward_hook(
                self._record_last_decoder_cross_attention_weights
            )

        if config.use_attention_mask_projection:
            self.attention_mask_projections = self._build_attention_mask_projections()

    def forward(
        self, batch: dict[str, Tensor]
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None], dict[str, Tensor]]:
        """Run the network on a batch.

        Args:
            batch (dict[str, Tensor]): Batch with the camera image list.

        Returns:
            tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None], dict[str, Tensor]]: Actions, latent mean and log variance, and auxiliary outputs.
        """
        # Encode the latent style variable.
        latent_sample, latent_mean, latent_log_variance = self._encode_latent(batch)

        # Build the encoder inputs.
        (
            encoder_tokens,
            encoder_position_embedding,
            token_slice_per_camera,
            token_grid_shape_per_camera,
        ) = self._build_encoder_inputs(batch, latent_sample)

        # Run the ACT transformer.
        _, decoder_output = self._run_transformer(encoder_tokens, encoder_position_embedding)
        last_decoder_cross_attention_weights = self.last_decoder_cross_attention_weights
        self.last_decoder_cross_attention_weights = None

        # Predict the actions.
        actions = self.action_head(decoder_output)

        # Predict the auxiliary outputs.
        auxiliary_outputs = self._predict_auxiliary_outputs(
            decoder_output,
            token_slice_per_camera,
            token_grid_shape_per_camera,
            last_decoder_cross_attention_weights,
        )

        return actions, (latent_mean, latent_log_variance), auxiliary_outputs

    def _build_attention_mask_projections(self) -> nn.ModuleList:
        """Build one attention mask projection per camera with an object mask.

        Returns:
            nn.ModuleList: Attention mask projections.
        """
        encoder_token_count = 1
        if self.config.robot_state_feature:
            encoder_token_count += self.config.state_history_length
        if self.config.env_state_feature:
            encoder_token_count += 1

        token_count_per_camera: dict[str, int] = {}
        for camera_key, feature in self.config.image_features.items():
            # The backbone only reads the image size here. Its normalization layers are frozen.
            with torch.no_grad():
                feature_map = self.backbone(torch.zeros(1, 3, *feature.shape[-2:]))["feature_map"]
            token_count_per_camera[camera_key] = feature_map.shape[-2] * feature_map.shape[-1]
        encoder_token_count += self.config.image_history_length * sum(token_count_per_camera.values())

        return nn.ModuleList(
            nn.Linear(self.config.chunk_size * encoder_token_count, token_count_per_camera[camera_key])
            for camera_key in self.config.object_mask_label_key_per_camera
        )

    def _encode_latent(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Encode the latent style variable.

        Args:
            batch (dict[str, Tensor]): Batch of observations.

        Returns:
            tuple[Tensor, Tensor | None, Tensor | None]: Latent sample, latent mean and latent log variance.
        """
        if self.config.use_vae and self.training:
            assert ACTION in batch, (
                "actions must be provided when using the variational objective in training mode."
            )

        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]
        device = (batch[OBS_STATE] if OBS_STATE in batch else batch[OBS_IMAGES][0]).device

        if not (self.config.use_vae and ACTION in batch and self.training):
            # When not using the VAE encoder, we set the latent to be all zeros.
            latent_sample = torch.zeros(
                [batch_size, self.config.latent_dim], dtype=torch.float32, device=device
            )
            return latent_sample, None, None

        # Prepare the input to the VAE encoder: [cls, *joint_space_configuration, *action_sequence].
        class_token_embedding = einops.repeat(
            self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size
        )  # (B, 1, D)
        if self.config.robot_state_feature:
            # The VAE encoder sees the current step of a state history.
            current_state = batch[OBS_STATE][:, -1] if batch[OBS_STATE].ndim == 3 else batch[OBS_STATE]
            robot_state_embedding = self.vae_encoder_robot_state_input_proj(current_state)
            robot_state_embedding = robot_state_embedding.unsqueeze(1)  # (B, 1, D)
        action_embedding = self.vae_encoder_action_input_proj(batch[ACTION])  # (B, S, D)

        if self.config.robot_state_feature:
            vae_encoder_input = [
                class_token_embedding,
                robot_state_embedding,
                action_embedding,
            ]  # (B, S+2, D)
        else:
            vae_encoder_input = [class_token_embedding, action_embedding]
        vae_encoder_input = torch.cat(vae_encoder_input, dim=1)

        position_embedding = self.vae_encoder_pos_enc.clone().detach()  # (1, S+2, D)

        # Key padding mask: the cls and robot state tokens are never padding (False).
        leading_token_is_pad = torch.full(
            (batch_size, 2 if self.config.robot_state_feature else 1),
            False,
            device=device,
        )
        key_padding_mask = torch.cat([leading_token_is_pad, batch["action_is_pad"]], dim=1)

        class_token_output = self.vae_encoder(
            vae_encoder_input.permute(1, 0, 2),
            pos_embed=position_embedding.permute(1, 0, 2),
            key_padding_mask=key_padding_mask,
        )[0]  # select the class token, with shape (B, D)
        latent_distribution_parameters = self.vae_encoder_latent_output_proj(class_token_output)
        latent_mean = latent_distribution_parameters[:, : self.config.latent_dim]
        # This is 2log(sigma). Done this way to match the original implementation.
        latent_log_variance = latent_distribution_parameters[:, self.config.latent_dim :]

        # Sample the latent with the reparameterization trick.
        latent_sample = latent_mean + latent_log_variance.div(2).exp() * torch.randn_like(latent_mean)
        return latent_sample, latent_mean, latent_log_variance

    def _build_encoder_inputs(
        self, batch: dict[str, Tensor], latent_sample: Tensor
    ) -> tuple[Tensor, Tensor, dict[str, slice], dict[str, tuple[int, int]]]:
        """Build the encoder tokens and their position embedding.

        Args:
            batch (dict[str, Tensor]): Batch with the camera image list.
            latent_sample (Tensor): Latent sample.

        Returns:
            tuple[Tensor, Tensor, dict[str, slice], dict[str, tuple[int, int]]]: Encoder tokens, position embedding, token slice per camera and token grid shape per camera.
        """
        # Build the encoder token blocks, each (sequence, batch, dim).
        encoder_token_blocks = [self.encoder_latent_input_proj(latent_sample).unsqueeze(0)]
        encoder_position_embedding_blocks = [self.encoder_1d_feature_pos_embed.weight.unsqueeze(1)]
        encoder_token_count = 1

        # Add the robot state, one token per history step.
        if self.config.robot_state_feature:
            state_history = _ensure_history_axis(
                batch[OBS_STATE],
                STATE_DIMENSIONS_WITHOUT_HISTORY,
                self.config.state_history_length,
                OBS_STATE,
            )
            state_tokens = self.encoder_robot_state_input_proj(state_history).transpose(0, 1)
            encoder_token_blocks.append(state_tokens)
            encoder_token_count += state_tokens.shape[0]

        # Add the environment state.
        if self.config.env_state_feature:
            encoder_token_blocks.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]).unsqueeze(0))
            encoder_token_count += 1

        # Add the camera images.
        token_slice_per_camera: dict[str, slice] = {}
        token_grid_shape_per_camera: dict[str, tuple[int, int]] = {}
        if self.config.image_features:
            for camera_index, (camera_key, image) in enumerate(
                zip(self.camera_keys, batch[OBS_IMAGES], strict=True)
            ):
                # Run every history step of the camera through the backbone as one batch.
                image_history = _ensure_history_axis(
                    image,
                    IMAGE_DIMENSIONS_WITHOUT_HISTORY,
                    self.config.image_history_length,
                    camera_key,
                )
                history_length = image_history.shape[1]
                image = image_history.flatten(0, 1)

                # Expand single-channel cameras to three channels.
                if camera_key in self.single_channel_camera_keys:
                    image = image.expand(-1, 3, -1, -1)

                camera_features = self.backbone(image)["feature_map"]
                camera_position_embedding = self.encoder_cam_feat_pos_embed(camera_features).to(
                    dtype=camera_features.dtype
                )

                # Add the camera identity embedding.
                if self.config.use_camera_identity_embedding:
                    camera_identity = self.encoder_camera_identity_embedding.weight[camera_index]
                    camera_position_embedding = camera_position_embedding + camera_identity.view(1, -1, 1, 1)

                # Add the history step embedding, one per step from oldest to current.
                camera_position_embedding = camera_position_embedding.expand(history_length, -1, -1, -1)
                if self.config.image_history_length > 1:
                    history_step_embedding = self.encoder_history_step_embedding.weight.view(
                        history_length, -1, 1, 1
                    )
                    camera_position_embedding = camera_position_embedding + history_step_embedding

                # Project the camera features.
                camera_features = self.encoder_img_feat_input_proj(camera_features)

                # The object mask supervises the tokens of the current step, the last block of the camera.
                grid_height, grid_width = camera_features.shape[-2:]
                grid_token_count = grid_height * grid_width
                current_step_first_token_index = encoder_token_count + (history_length - 1) * grid_token_count
                token_slice_per_camera[camera_key] = slice(
                    current_step_first_token_index, current_step_first_token_index + grid_token_count
                )
                token_grid_shape_per_camera[camera_key] = (grid_height, grid_width)

                # Rearrange features to (sequence, batch, dim).
                camera_features = einops.rearrange(
                    camera_features, "(b t) c h w -> (t h w) b c", t=history_length
                )
                camera_position_embedding = einops.rearrange(
                    camera_position_embedding, "t c h w -> (t h w) 1 c"
                )

                # Add the camera features
                encoder_token_blocks.append(camera_features)
                encoder_position_embedding_blocks.append(camera_position_embedding)
                encoder_token_count += camera_features.shape[0]

        return (
            torch.cat(encoder_token_blocks, dim=0),
            torch.cat(encoder_position_embedding_blocks, dim=0),
            token_slice_per_camera,
            token_grid_shape_per_camera,
        )

    def _run_transformer(
        self, encoder_tokens: Tensor, encoder_position_embedding: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Run the transformer encoder and decoder.

        Args:
            encoder_tokens (Tensor): Encoder tokens.
            encoder_position_embedding (Tensor): Encoder position embedding.

        Returns:
            tuple[Tensor, Tensor]: Encoder output and decoder output.
        """
        encoder_output = self.encoder(encoder_tokens, pos_embed=encoder_position_embedding)
        decoder_input = torch.zeros(
            (self.config.chunk_size, encoder_tokens.shape[1], self.config.dim_model),
            dtype=encoder_position_embedding.dtype,
            device=encoder_position_embedding.device,
        )
        decoder_output = self.decoder(
            decoder_input,
            encoder_output,
            encoder_pos_embed=encoder_position_embedding,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )

        # Move back to (B, S, C).
        return encoder_output, decoder_output.transpose(0, 1)

    def _record_last_decoder_cross_attention_weights(
        self, module: nn.Module, inputs: tuple, output: tuple
    ) -> None:
        """Store the last decoder layer's cross-attention weights.

        Args:
            module (nn.Module): Cross-attention module.
            inputs (tuple): Module inputs.
            output (tuple): Attention output and head-averaged weights (B, chunk, N).
        """
        del module, inputs
        self.last_decoder_cross_attention_weights = output[1]

    def _predict_auxiliary_outputs(
        self,
        decoder_output: Tensor,
        token_slice_per_camera: dict[str, slice],
        token_grid_shape_per_camera: dict[str, tuple[int, int]],
        last_decoder_cross_attention_weights: Tensor | None,
    ) -> dict[str, Tensor]:
        """Predict the object distance and stage logits, and the object attention outputs per camera.

        Args:
            decoder_output (Tensor): Decoder output.
            token_slice_per_camera (dict[str, slice]): Token slice per camera.
            token_grid_shape_per_camera (dict[str, tuple[int, int]]): Token grid shape per camera.
            last_decoder_cross_attention_weights (Tensor | None): Head-averaged cross-attention weights.

        Returns:
            dict[str, Tensor]: Auxiliary outputs.
        """
        auxiliary_outputs: dict[str, Tensor] = {}

        head_input = decoder_output
        if self.config.stage_feature_dimension is not None:
            head_input = self.stage_feature_projection(decoder_output)

        # Predict the object distance.
        if self.config.object_distance_label_key is not None:
            auxiliary_outputs["object_distance"] = self.object_distance_head(head_input).squeeze(-1)

        # Predict the stage logits.
        if self.config.stage_label_key is not None:
            auxiliary_outputs["stage_logits"] = self.stage_head(head_input)

        if last_decoder_cross_attention_weights is None:
            return auxiliary_outputs

        for camera_index, (camera_key, mask_label_key) in enumerate(
            self.config.object_mask_label_key_per_camera.items()
        ):
            grid_height, grid_width = token_grid_shape_per_camera[camera_key]
            if self.config.use_attention_mask_projection:
                # Map the attention weights of all queries and encoder tokens to the camera's mask grid.
                mask_logits = self.attention_mask_projections[camera_index](
                    last_decoder_cross_attention_weights.flatten(1)
                )
                auxiliary_outputs[f"{mask_label_key}{ATTENTION_MASK_LOGITS_KEY_SUFFIX}"] = mask_logits.view(
                    -1, grid_height, grid_width
                )
            else:
                # Camera's decoder cross-attention on its token grid.
                camera_attention = last_decoder_cross_attention_weights[
                    ..., token_slice_per_camera[camera_key]
                ]
                auxiliary_outputs[f"{mask_label_key}{LAST_DECODER_CROSS_ATTENTION_WEIGHTS_KEY_SUFFIX}"] = (
                    einops.rearrange(camera_attention, "b q (h w) -> b q h w", h=grid_height, w=grid_width)
                )

        return auxiliary_outputs


def _ensure_history_axis(
    value: Tensor, dimensions_without_history: int, history_length: int, key: str
) -> Tensor:
    if value.ndim == dimensions_without_history:
        value = value.unsqueeze(1)
    if value.shape[1] != history_length:
        raise ValueError(f"{key} has {value.shape[1]} history steps but the policy expects {history_length}.")
    return value
