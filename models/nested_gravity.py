from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class NestedGravitationalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        gravity_dim: int = 16,
        num_centers: int = 8,
        num_parent_centers: int = 2,
        num_universe_levels: int = 2,
        universe_shrink_factor: float = 2.0,
        universe_density_threshold: float = 1.5,
        universe_switch_sharpness: float = 4.0,
        local_window: int = 16,
        dropout: float = 0.0,
        epsilon: float = 0.1,
        gravity_power: float = 1.0,
        force_clip: float = 5.0,
        temperature: float = 0.5,
        ema_alpha: float = 0.05,
        use_local_gravity: bool = True,
        use_nesting: bool = True,
        use_nested_bridges: bool = False,
        bridge_strength: float = 1.0,
        use_repulsion: bool = False,
        normalize_local_force: bool = False,
        use_ncm_blocks: bool = False,
        **_: Dict,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gravity_dim = gravity_dim
        self.num_centers = num_centers
        self.num_parent_centers = num_parent_centers
        self.num_universe_levels = num_universe_levels
        self.universe_shrink_factor = universe_shrink_factor
        self.universe_density_threshold = universe_density_threshold
        self.universe_switch_sharpness = universe_switch_sharpness
        self.local_window = local_window
        self.epsilon = epsilon
        self.gravity_power = gravity_power
        self.force_clip = force_clip
        self.temperature = temperature
        self.ema_alpha = ema_alpha
        self.use_local_gravity = use_local_gravity
        self.use_nesting = use_nesting
        self.use_nested_bridges = use_nested_bridges
        self.bridge_strength = bridge_strength
        self.use_repulsion = use_repulsion
        self.normalize_local_force = normalize_local_force
        self.use_ncm_blocks = use_ncm_blocks
        self.num_coarse_codes = 4

        if use_nested_bridges:
            if num_parent_centers < 1:
                raise ValueError("num_parent_centers must be positive when nested bridges are enabled")
            if num_universe_levels < 2:
                raise ValueError("num_universe_levels must be at least 2 when nested bridges are enabled")
            if universe_shrink_factor <= 1.0:
                raise ValueError("universe_shrink_factor must be greater than 1")

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_net = nn.Sequential(
            nn.Linear(embedding_dim + hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, gravity_dim),
        )
        self.local_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + gravity_dim + 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.local_direction = nn.Linear(gravity_dim, hidden_dim)
        self.local_value = nn.Linear(hidden_dim, hidden_dim)
        self.center_direction = nn.Linear(gravity_dim, hidden_dim)
        self.center_value_proj = nn.Linear(hidden_dim, hidden_dim)
        if self.use_nested_bridges:
            self.parent_centers = nn.Parameter(torch.randn(num_parent_centers, gravity_dim) * 0.1)
            higher_center_counts = []
            previous_count = num_parent_centers
            for _ in range(num_universe_levels - 2):
                previous_count = max(1, int(previous_count / universe_shrink_factor))
                higher_center_counts.append(previous_count)
            self.higher_universe_centers = nn.ParameterList(
                [nn.Parameter(torch.randn(count, gravity_dim) * 0.1) for count in higher_center_counts]
            )
            self.universe_center_counts = [num_centers, num_parent_centers, *higher_center_counts]
            self.bridge_value_proj = nn.Linear(hidden_dim, hidden_dim)
            self.bridge_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gru_cell = nn.GRUCell(embedding_dim + hidden_dim + hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        if self.use_ncm_blocks:
            self.coarse_head = nn.Linear(hidden_dim, self.num_coarse_codes)
            self.coarse_embedding = nn.Embedding(self.num_coarse_codes, hidden_dim)
            self.second_output_projection = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.centers = nn.Parameter(torch.randn(num_centers, gravity_dim) * 0.1)
        self.register_buffer("center_values", torch.zeros(num_centers, hidden_dim))
        self.latest_metrics: Dict[str, float] = {}
        self.latest_trace: Dict[str, list] = {}

    def _kernel(self, squared_distance: torch.Tensor) -> torch.Tensor:
        return 1.0 / torch.pow(squared_distance + self.epsilon ** 2, self.gravity_power / 2.0)

    def _density_switch(self, loads: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        expected_load = loads.sum(dim=-1, keepdim=True) / loads.size(-1)
        relative_density = loads.max(dim=-1, keepdim=True).values / expected_load.clamp_min(1e-6)
        switch = torch.sigmoid(
            (relative_density - self.universe_density_threshold) * self.universe_switch_sharpness
        )
        return relative_density, switch

    def _combine_local_force(
        self,
        gate: torch.Tensor,
        kernel: torch.Tensor,
        direction: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Unclipped pull of the neighbors, shape (batch, hidden).

        gate and kernel are (batch, neighbors), direction and values are
        (batch, neighbors, hidden). With normalize_local_force the sum is divided
        by the total kernel weight, so it does not grow with the neighbor count.
        """
        force = ((gate * kernel).unsqueeze(-1) * direction * values).sum(dim=1)
        if self.normalize_local_force:
            force = force / kernel.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return force

    def _update_centers(
        self,
        center_values: torch.Tensor,
        assignments: torch.Tensor,
        hidden_state: torch.Tensor,
    ) -> torch.Tensor:
        """EMA step of each sequence's own center values, so batch rows never mix.

        center_values is (batch, centers, hidden), assignments (batch, centers),
        hidden_state (batch, hidden). Matches a batch of one, as used by the chat.
        """
        with torch.no_grad():
            mass = assignments.unsqueeze(-1)
            weighted_hidden = mass * hidden_state.unsqueeze(1) / mass.clamp_min(1e-6)
            decay = self.ema_alpha * mass
            return center_values * (1.0 - decay) + decay * weighted_hidden

    def repulsion_regularization(self) -> torch.Tensor:
        if not self.use_repulsion or self.num_centers < 2:
            return self.centers.new_tensor(0.0)
        delta = self.centers.unsqueeze(1) - self.centers.unsqueeze(0)
        dist2 = delta.pow(2).sum(dim=-1) + torch.eye(self.num_centers, device=self.centers.device)
        inv = 1.0 / torch.pow(dist2 + self.epsilon ** 2, (self.gravity_power + 2.0) / 2.0)
        mask = 1.0 - torch.eye(self.num_centers, device=self.centers.device)
        return (delta.pow(2).sum(dim=-1) * inv * mask).mean()

    def center_norm_regularization(self) -> torch.Tensor:
        return ((self.centers.norm(dim=-1) - 1.0) ** 2).mean()

    def _predict_ncm_block(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict a discrete coarse code from causal h_t and decode both pair positions in parallel."""
        coarse_logits = self.coarse_head(hidden_states)
        predicted_coarse = coarse_logits.argmax(dim=-1)
        conditioned = hidden_states + self.coarse_embedding(predicted_coarse)
        first_logits = self.output_projection(conditioned)
        second_logits = self.second_output_projection(conditioned)
        return {
            "first_logits": first_logits,
            "second_logits": second_logits,
            "coarse_logits": coarse_logits,
            "predicted_coarse": predicted_coarse,
        }

    def _forward_backbone(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, sequence_length = tokens.shape
        device = tokens.device
        embedded = self.dropout(self.embedding(tokens))
        h_prev = embedded.new_zeros(batch_size, self.hidden_dim)
        hidden_history = []
        position_history = []
        logits = []
        local_force_norms = []
        nesting_force_norms = []
        bridge_force_norms = []
        parent_entropies = []
        universe_densities = []
        universe_switches = []
        center_entropies = []
        clipped_fraction = []
        token_center_distances = []
        token_token_distances = []
        assignment_history = []
        # Each sequence starts from the stored values and keeps its own copy.
        center_values = self.center_values.detach().repeat(batch_size, 1, 1)
        center_loads = embedded.new_zeros(batch_size, self.num_centers)
        positions_trace = []
        assignment_trace = []
        entropy_trace = []
        local_force_trace = []
        nesting_force_trace = []
        bridge_force_trace = []
        interaction_trace = embedded.new_zeros(sequence_length, sequence_length)

        for t in range(sequence_length):
            embedding_t = embedded[:, t, :]
            position_input = torch.cat([embedding_t, h_prev], dim=-1)
            r_t = self.position_net(position_input)

            local_force = embedded.new_zeros(batch_size, self.hidden_dim)
            if self.use_local_gravity and hidden_history:
                start = max(0, len(hidden_history) - self.local_window)
                prev_hidden = torch.stack(hidden_history[start:], dim=1)
                prev_positions = torch.stack(position_history[start:], dim=1)
                delta = prev_positions - r_t.unsqueeze(1)
                dist2 = delta.pow(2).sum(dim=-1)
                token_token_distances.append(torch.sqrt(dist2 + self.epsilon ** 2).mean())
                kernel = self._kernel(dist2)
                cosine = F.cosine_similarity(
                    r_t.unsqueeze(1).expand_as(prev_positions),
                    prev_positions,
                    dim=-1,
                    eps=1e-8,
                )
                gate_input = torch.cat(
                    [
                        h_prev.unsqueeze(1).expand(-1, prev_hidden.size(1), -1),
                        prev_hidden,
                        delta,
                        kernel.unsqueeze(-1),
                        cosine.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                gate = torch.sigmoid(self.local_gate(gate_input)).squeeze(-1)
                direction = torch.tanh(self.local_direction(delta))
                values = self.local_value(prev_hidden)
                raw_force = self._combine_local_force(gate, kernel, direction, values)
                local_force = torch.clamp(raw_force, min=-self.force_clip, max=self.force_clip)
                clipped_fraction.append((raw_force.abs() > self.force_clip).float().mean())
                interaction_trace[t, start : start + prev_hidden.size(1)] = (gate[0] * kernel[0]).detach()
            else:
                token_token_distances.append(embedded.new_tensor(0.0))
                clipped_fraction.append(embedded.new_tensor(0.0))

            logits_scores = (r_t @ self.centers.t()) / max(self.temperature, 1e-6)
            assignments = torch.softmax(logits_scores, dim=-1)
            center_loads = center_loads + assignments
            assignment_history.append(assignments)
            entropy = -(assignments * torch.log(assignments.clamp_min(1e-8))).sum(dim=-1)
            center_entropies.append(entropy.mean())
            entropy_trace.append(entropy[0].detach())
            center_delta = self.centers.unsqueeze(0) - r_t.unsqueeze(1)
            center_dist2 = center_delta.pow(2).sum(dim=-1)
            token_center_distances.append(torch.sqrt(center_dist2 + self.epsilon ** 2).mean())

            nesting_force = embedded.new_zeros(batch_size, self.hidden_dim)
            bridge_force = embedded.new_zeros(batch_size, self.hidden_dim)
            if self.use_nesting:
                center_kernel = self._kernel(center_dist2)
                direction = torch.tanh(self.center_direction(center_delta))
                projected_center_values = self.center_value_proj(center_values)
                raw_force = (assignments * center_kernel).unsqueeze(-1) * direction * projected_center_values
                nesting_force = torch.clamp(raw_force.sum(dim=1), min=-self.force_clip, max=self.force_clip)

                if self.use_nested_bridges:
                    universe_centers = [self.centers, self.parent_centers, *self.higher_universe_centers]
                    level_positions = universe_centers[0]
                    level_values = center_values
                    level_assignments = assignments
                    level_loads = center_loads
                    bridge_context = embedded.new_zeros(batch_size, self.hidden_dim)
                    route_probability = embedded.new_ones(batch_size, 1)
                    step_densities = []
                    step_switches = []
                    for upper_positions in universe_centers[1:]:
                        bridge_scores = (level_positions @ upper_positions.t()) / max(self.temperature, 1e-6)
                        lower_to_upper = torch.softmax(bridge_scores, dim=-1)
                        upper_mass = lower_to_upper.sum(dim=0, keepdim=True).t().clamp_min(1e-6)
                        upper_values = (lower_to_upper.t() @ level_values) / upper_mass
                        upper_assignments = level_assignments @ lower_to_upper
                        upper_loads = level_loads @ lower_to_upper

                        relative_density, switch = self._density_switch(level_loads)
                        route_probability = route_probability * switch
                        bridge_context = bridge_context + route_probability * torch.einsum(
                            "bu,buh->bh", upper_assignments, upper_values
                        )
                        step_densities.append(relative_density.mean())
                        step_switches.append(route_probability.mean())

                        parent_entropy = -(lower_to_upper * torch.log(lower_to_upper.clamp_min(1e-8))).sum(dim=-1)
                        parent_entropies.append(parent_entropy.mean())
                        level_positions = upper_positions
                        level_values = upper_values
                        level_assignments = upper_assignments
                        level_loads = upper_loads

                    bridge_gate = torch.sigmoid(self.bridge_gate(torch.cat([h_prev, bridge_context], dim=-1)))
                    bridge_force = bridge_gate * torch.tanh(self.bridge_value_proj(bridge_context))
                    bridge_force = torch.clamp(
                        self.bridge_strength * bridge_force,
                        min=-self.force_clip,
                        max=self.force_clip,
                    )
                    nesting_force = torch.clamp(
                        nesting_force + bridge_force,
                        min=-self.force_clip,
                        max=self.force_clip,
                    )
                    universe_densities.append(torch.stack(step_densities))
                    universe_switches.append(torch.stack(step_switches))

            cell_input = torch.cat([embedding_t, local_force, nesting_force], dim=-1)
            h_t = self.gru_cell(cell_input, h_prev)
            h_t = self.layer_norm(h_t)

            if self.use_nesting:
                center_values = self._update_centers(center_values, assignments, h_t)

            hidden_history.append(h_t)
            position_history.append(r_t)
            local_force_norms.append(local_force.norm(dim=-1).mean())
            nesting_force_norms.append(nesting_force.norm(dim=-1).mean())
            bridge_force_norms.append(bridge_force.norm(dim=-1).mean())
            positions_trace.append(r_t[0].detach())
            assignment_trace.append(assignments[0].detach())
            local_force_trace.append(local_force[0].norm().detach())
            nesting_force_trace.append(nesting_force[0].norm().detach())
            bridge_force_trace.append(bridge_force[0].norm().detach())
            if not self.use_ncm_blocks:
                logits.append(self.output_projection(h_t))
            h_prev = h_t

        stacked_hidden = torch.stack(hidden_history, dim=1)
        stacked_logits = None if self.use_ncm_blocks else torch.stack(logits, dim=1)
        assignment_tensor = torch.stack(assignment_history, dim=1)
        mean_q = assignment_tensor.mean(dim=(0, 1)) if assignment_history else torch.full((self.num_centers,), 1.0 / self.num_centers, device=device)
        effective_num_centers = torch.exp(-(mean_q * torch.log(mean_q.clamp_min(1e-8))).sum())
        center_usage = assignment_tensor.argmax(dim=-1).reshape(-1).bincount(minlength=self.num_centers).float()
        center_usage = center_usage / center_usage.sum().clamp_min(1.0)
        self.latest_metrics = {
            "mean_local_force_norm": torch.stack(local_force_norms).mean().item(),
            "mean_nesting_force_norm": torch.stack(nesting_force_norms).mean().item(),
            "mean_bridge_force_norm": torch.stack(bridge_force_norms).mean().item(),
            "parent_center_entropy": torch.stack(parent_entropies).mean().item() if parent_entropies else 0.0,
            "mean_universe_density": torch.stack(universe_densities).mean().item() if universe_densities else 0.0,
            "mean_universe_switch": torch.stack(universe_switches).mean().item() if universe_switches else 0.0,
            "active_universe_level": (
                1.0 + torch.stack(universe_switches).mean(dim=0).sum().item() if universe_switches else 1.0
            ),
            "universe_center_counts": getattr(self, "universe_center_counts", [self.num_centers]),
            "center_entropy": torch.stack(center_entropies).mean().item(),
            "effective_num_centers": effective_num_centers.item(),
            "clipped_force_fraction": torch.stack(clipped_fraction).mean().item(),
            "mean_token_center_distance": torch.stack(token_center_distances).mean().item(),
            "mean_token_token_distance": torch.stack(token_token_distances).mean().item(),
            "center_usage": center_usage.detach().cpu().tolist(),
            "center_norm_regularization": self.center_norm_regularization().item(),
            "repulsion_regularization": self.repulsion_regularization().item(),
        }
        self.latest_trace = {
            "positions": torch.stack(positions_trace).cpu().tolist(),
            "assignments": torch.stack(assignment_trace).cpu().tolist(),
            "center_entropy_by_position": torch.stack(entropy_trace).cpu().tolist(),
            "local_force_norms_by_position": torch.stack(local_force_trace).cpu().tolist(),
            "nesting_force_norms_by_position": torch.stack(nesting_force_trace).cpu().tolist(),
            "bridge_force_norms_by_position": torch.stack(bridge_force_trace).cpu().tolist(),
            "interaction_strength": interaction_trace.cpu().tolist(),
        }
        if self.training and self.use_nesting:
            with torch.no_grad():
                # The checkpoint keeps one (centers, hidden) table: the batch mean.
                self.center_values.copy_(center_values.mean(dim=0))
        return stacked_hidden, stacked_logits

    def forward_block(
        self,
        tokens: torch.Tensor,
        return_metrics: bool = False,
    ) -> Dict[str, torch.Tensor] | Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        if not self.use_ncm_blocks:
            raise ValueError("forward_block is only available when use_ncm_blocks=True")
        hidden_states, _ = self._forward_backbone(tokens)
        block_outputs = self._predict_ncm_block(hidden_states)
        if return_metrics:
            return block_outputs, dict(self.latest_metrics)
        return block_outputs

    def forward(self, tokens: torch.Tensor, return_metrics: bool = False) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        hidden_states, stacked_logits = self._forward_backbone(tokens)
        if self.use_ncm_blocks:
            stacked_logits = self._predict_ncm_block(hidden_states)["first_logits"]
        assert stacked_logits is not None
        if return_metrics:
            return stacked_logits, dict(self.latest_metrics)
        return stacked_logits
