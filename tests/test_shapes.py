import unittest

import torch

from models import CausalTransformerLM, GRULanguageModel, NestedGravitationalLM


class ShapeTests(unittest.TestCase):
    def test_output_shapes(self):
        batch = torch.randint(0, 16, (4, 12))
        models = [
            NestedGravitationalLM(vocab_size=16, embedding_dim=32, hidden_dim=32, gravity_dim=8, num_centers=4, local_window=4),
            GRULanguageModel(vocab_size=16, embedding_dim=32, hidden_dim=32),
            CausalTransformerLM(vocab_size=16, embedding_dim=32, hidden_dim=32, max_sequence_length=16),
        ]
        for model in models:
            logits = model(batch)
            self.assertEqual(tuple(logits.shape), (4, 12, 16))

    def test_nested_bridges_add_hierarchical_force(self):
        model = NestedGravitationalLM(
            vocab_size=16,
            embedding_dim=32,
            hidden_dim=32,
            gravity_dim=8,
            num_centers=8,
            num_parent_centers=4,
            num_universe_levels=4,
            universe_shrink_factor=2.0,
            local_window=4,
            use_nested_bridges=True,
        )

        logits, metrics = model(torch.randint(0, 16, (2, 12)), return_metrics=True)

        self.assertEqual(tuple(logits.shape), (2, 12, 16))
        self.assertGreater(metrics["mean_bridge_force_norm"], 0.0)
        self.assertGreater(metrics["parent_center_entropy"], 0.0)
        self.assertEqual(metrics["universe_center_counts"], [8, 4, 2, 1])
        self.assertGreaterEqual(metrics["active_universe_level"], 1.0)
        self.assertLessEqual(metrics["active_universe_level"], 4.0)

    def test_dense_universe_switches_upward(self):
        model = NestedGravitationalLM(
            vocab_size=16,
            num_centers=4,
            num_parent_centers=2,
            use_nested_bridges=True,
            universe_density_threshold=1.5,
            universe_switch_sharpness=4.0,
        )

        uniform_density, uniform_switch = model._density_switch(torch.tensor([[2.0, 2.0, 2.0, 2.0]]))
        dense_density, dense_switch = model._density_switch(torch.tensor([[7.0, 1.0, 0.0, 0.0]]))

        self.assertAlmostEqual(uniform_density.item(), 1.0)
        self.assertGreater(dense_density.item(), uniform_density.item())
        self.assertGreater(dense_switch.item(), uniform_switch.item())

    def test_center_value_checkpoint_format_is_unchanged(self):
        kwargs = dict(vocab_size=16, embedding_dim=32, hidden_dim=32, gravity_dim=8, num_centers=4, local_window=4)
        source = NestedGravitationalLM(**kwargs)
        state = source.state_dict()
        state["center_values"] = torch.ones(4, 32)
        model = NestedGravitationalLM(**kwargs)

        model.load_state_dict(state)
        model.train()
        model(torch.randint(0, 16, (3, 6)))

        self.assertEqual(set(model.state_dict()), set(state))
        self.assertEqual(tuple(model.center_values.shape), (4, 32))
        self.assertFalse(torch.equal(model.center_values, torch.ones(4, 32)))

    def test_normalized_local_force_ignores_the_neighbor_count(self):
        model = NestedGravitationalLM(vocab_size=16, hidden_dim=2, normalize_local_force=True)

        def force(neighbors):
            gate = torch.full((1, neighbors), 0.5)
            kernel = torch.full((1, neighbors), 4.0)
            direction = torch.tensor([1.0, -1.0]).expand(1, neighbors, 2)
            values = torch.tensor([2.0, 3.0]).expand(1, neighbors, 2)
            return model._combine_local_force(gate, kernel, direction, values)

        self.assertTrue(torch.allclose(force(1), torch.tensor([[1.0, -1.5]])))
        self.assertTrue(torch.allclose(force(16), force(1)))

    def test_forward_applies_the_local_force_normalization(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 16, (2, 12))
        plain = NestedGravitationalLM(vocab_size=16, embedding_dim=32, hidden_dim=32, local_window=4).eval()
        normalized = NestedGravitationalLM(
            vocab_size=16, embedding_dim=32, hidden_dim=32, local_window=4, normalize_local_force=True
        ).eval()
        normalized.load_state_dict(plain.state_dict())

        with torch.no_grad():
            plain_logits, plain_metrics = plain(tokens, return_metrics=True)
            normalized_logits, normalized_metrics = normalized(tokens, return_metrics=True)

        self.assertFalse(torch.allclose(plain_logits, normalized_logits))
        # Untrained positions lie close together, so the kernel weights sum to more than one.
        self.assertLess(normalized_metrics["mean_local_force_norm"], plain_metrics["mean_local_force_norm"])

    def test_local_force_normalization_is_off_by_default(self):
        model = NestedGravitationalLM(vocab_size=16, hidden_dim=2)
        ones = torch.ones(1, 3)

        force = model._combine_local_force(ones, ones, torch.ones(1, 3, 2), torch.ones(1, 3, 2))

        self.assertTrue(torch.equal(force, torch.full((1, 2), 3.0)))

    def test_ncm_blocks_shapes_metrics_traces_and_parameter_compatibility(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 16, (2, 10))
        kwargs = dict(vocab_size=16, embedding_dim=32, hidden_dim=32, gravity_dim=8, num_centers=4, local_window=4)
        plain = NestedGravitationalLM(**kwargs)
        ncm = NestedGravitationalLM(**kwargs, use_ncm_blocks=True)

        self.assertFalse(plain.use_ncm_blocks)
        with self.assertRaises(ValueError):
            plain.forward_block(tokens)

        added_keys = set(ncm.state_dict()) - set(plain.state_dict())
        self.assertEqual(
            added_keys,
            {
                "coarse_head.weight",
                "coarse_head.bias",
                "coarse_embedding.weight",
                "second_output_projection.weight",
                "second_output_projection.bias",
            },
        )
        self.assertEqual(set(plain.state_dict()) - set(ncm.state_dict()), set())

        ncm.eval()
        with torch.no_grad():
            normal_logits, normal_metrics = ncm(tokens, return_metrics=True)
            block_outputs, block_metrics = ncm.forward_block(tokens, return_metrics=True)

        self.assertEqual(tuple(normal_logits.shape), (2, 10, 16))
        self.assertEqual(tuple(block_outputs["first_logits"].shape), (2, 10, 16))
        self.assertEqual(tuple(block_outputs["second_logits"].shape), (2, 10, 16))
        self.assertEqual(tuple(block_outputs["coarse_logits"].shape), (2, 10, 4))
        self.assertEqual(tuple(block_outputs["predicted_coarse"].shape), (2, 10))
        self.assertTrue(torch.equal(block_outputs["predicted_coarse"], block_outputs["coarse_logits"].argmax(dim=-1)))
        self.assertTrue(torch.allclose(normal_logits, block_outputs["first_logits"], atol=1e-6))
        self.assertEqual(set(normal_metrics), set(block_metrics))
        self.assertEqual(len(ncm.latest_trace["positions"]), 10)
        self.assertEqual(len(ncm.latest_trace["assignments"]), 10)
        self.assertEqual(tuple(ncm.center_values.shape), (4, 32))

        ncm.train()
        ncm.forward_block(tokens)
        self.assertEqual(tuple(ncm.center_values.shape), (4, 32))

    def test_ncm_predicted_coarse_code_changes_both_character_distributions(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 16, (2, 6))
        model = NestedGravitationalLM(
            vocab_size=16,
            embedding_dim=16,
            hidden_dim=16,
            gravity_dim=8,
            num_centers=4,
            local_window=4,
            use_ncm_blocks=True,
        ).eval()

        with torch.no_grad():
            model.coarse_head.weight.zero_()
            model.coarse_embedding.weight.copy_(torch.arange(64, dtype=torch.float32).reshape(4, 16) * 0.25)

            model.coarse_head.bias.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0]))
            out_code_0 = model.forward_block(tokens)

            model.coarse_head.bias.copy_(torch.tensor([0.0, 5.0, 0.0, 0.0]))
            out_code_1 = model.forward_block(tokens)

        self.assertTrue((out_code_0["predicted_coarse"] == 0).all().item())
        self.assertTrue((out_code_1["predicted_coarse"] == 1).all().item())
        self.assertFalse(torch.allclose(out_code_0["first_logits"], out_code_1["first_logits"]))
        self.assertFalse(torch.allclose(out_code_0["second_logits"], out_code_1["second_logits"]))


if __name__ == "__main__":
    unittest.main()
