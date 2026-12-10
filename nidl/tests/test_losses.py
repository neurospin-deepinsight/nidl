##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

import unittest
from unittest import mock

import numpy as np
import torch
from torch.distributions import Normal, Laplace, Bernoulli

from nidl.losses import (
    BarlowTwinsLoss,
    DINOLoss,
    IBOTPatchLoss,
    KoLeoLoss,
    InfoNCE,
    YAwareInfoNCE,
    KernelMetric,
    BetaVAELoss,
    DCLLoss,
    DCLWLoss,
    CoMMLoss,
)
from nidl.losses.dino import sinkhorn_knopp

class TestSSLLosses(unittest.TestCase):
    """ Test backbones.
    """

    def tearDown(self):
        """ Run after each test.
        """
        pass

    def test_infonce(self):
        """ Test InfoNCE loss is computed correctly.
        """
        for temperature in [0.1, 1.0, 5.0]:
            for batch_size in [1, 10]:
                for n_embedding in [1, 10]:
                    z1 = torch.rand(
                        batch_size, n_embedding)
                    z2 = torch.rand(
                        batch_size, n_embedding)
                    infonce = InfoNCE(temperature=temperature)
                    # Perfect alignment
                    loss_low = infonce(z1, z1)
                    # random alignment
                    loss_high = infonce(z1, z2)
                    assert loss_low <= loss_high, (
                        f"InfoNCE loss should be lower for aligned embeddings, "
                        f"got {loss_low} vs {loss_high}"
                    )
                    assert loss_low >= 0, "InfoNCE loss should be positive."
    
    def test_barlowtwins(self):
        """Test BarlowTwins loss is computed correctly.
        """
        lambd = 0.
        for batch_size in [5, 10]:
            for n_embedding in [5, 10]:
                z1 = torch.rand(
                    batch_size, n_embedding)
                barlowtwins = BarlowTwinsLoss(lambd)
                loss = barlowtwins(z1, z1)
                assert np.allclose(loss.numpy(), 0., atol=1e-10), (
                    "For an autocorrelation, diagonal elements should be equal "
                    "to 1, thus the invariance term should be equal to 0"
                )

    def test_barlowtwins_str(self):
        loss_fn = BarlowTwinsLoss(lambd=0.01)
        self.assertEqual(str(loss_fn), "BarlowTwinsLoss(lambd=0.01)")

    def test_barlowtwins_loss_batch_gt_1(self):
        # Typical batch size > 1
        torch.manual_seed(0)
        z1 = torch.randn(4, 5)
        z2 = torch.randn(4, 5)

        loss_fn = BarlowTwinsLoss(lambd=0.01)
        loss = loss_fn(z1, z2)

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.dim(), 0)  # should be scalar tensor
        self.assertGreater(loss.item(), 0)  # loss should be positive

    def test_barlowtwins_loss_batch_eq_1(self):
        # Edge case: batch size = 1
        torch.manual_seed(0)
        z1 = torch.randn(1, 5)
        z2 = torch.randn(1, 5)

        loss_fn = BarlowTwinsLoss(lambd=0.01)
        loss = loss_fn(z1, z2)

        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.dim(), 0)  # should be scalar tensor

    def test_barlowtwins_gradients(self):
        # Check that the loss is differentiable
        z1 = torch.randn(4, 5, requires_grad=True)
        z2 = torch.randn(4, 5, requires_grad=True)

        loss_fn = BarlowTwinsLoss()
        loss = loss_fn(z1, z2)
        loss.backward()

        self.assertIsNotNone(z1.grad)
        self.assertIsNotNone(z2.grad)
        self.assertEqual(z1.grad.shape, z1.shape)
        self.assertEqual(z2.grad.shape, z2.shape)

    def test_yaware(self):
        """ Test y-Aware loss is computed correctly.
        """
        for temperature in [0.1, 1.0, 5.0]:
            for batch_size in [1, 10]:
                for n_embedding in [1, 10]:
                    for bandwidth in [0.1, 1.0]:
                        z1 = torch.rand(batch_size, n_embedding)
                        z2 = torch.rand(batch_size, n_embedding)
                        # Ensures all labels are different and sufficiently spaced
                        # compared to the bandwidth
                        labels = torch.arange(0, 3*batch_size, step=3).reshape(-1, 1)
                        yaware_infonce = YAwareInfoNCE(bandwidth=bandwidth, temperature=temperature)
                        # Perfect alignment for same labels
                        loss_low = yaware_infonce(z1, z1, labels=labels)
                        # random alignment
                        loss_high = yaware_infonce(z1, z2, labels=labels)
                        assert loss_low <= loss_high, (
                            f"y-Aware InfoNCE loss should be lower for aligned embeddings, "
                            f"got {loss_low} vs {loss_high}"
                        )
                        assert loss_low >= 0, "y-Aware InfoNCE loss should be positive."
        # Test bandwidth computation
        z1 = torch.rand(10, 2)
        z2 = torch.rand(10, 2)
        labels = torch.rand(10, 3)
        covar = (labels.T @ labels).numpy()
        for bandwidth in ["scott", "silverman", covar]:
            kernel = KernelMetric(bandwidth=bandwidth)
            loss = YAwareInfoNCE(bandwidth=kernel)
            with self.assertRaises(TypeError): # kernel not fitted
                loss(z1, z2, labels)
            kernel.fit(labels)
            kernel_loss = loss(z1, z2, labels)
            assert  kernel_loss >= 0, "y-Aware InfoNCE loss should be positive."
            if not isinstance(bandwidth, str): # SDP matrix as bandwidth
                loss = YAwareInfoNCE(bandwidth=bandwidth)
                assert loss(z1, z2, labels) == kernel_loss
                assert np.allclose(kernel.inv_sqr_bandwidth_ @ \
                                   kernel.inv_sqr_bandwidth_ @ kernel.bandwidth, np.eye(3), atol=1e-6)
                assert np.allclose(kernel.inv_sqr_bandwidth_ @ kernel.sqr_bandwidth_, np.eye(3), atol=1e-6)
                assert np.allclose(kernel.sqr_bandwidth_ @ kernel.sqr_bandwidth_, kernel.bandwidth, atol=1e-6)
        with self.assertRaises(ValueError):
            # no SDP bandwidth
            loss = YAwareInfoNCE(bandwidth=[[1, 2, 3], [4, 5, 6], [7, 8, 9]])
            loss(z1, z2, labels)
        with self.assertRaises(ValueError):
            # negative values
            loss = YAwareInfoNCE(bandwidth=-np.eye(3))
            loss(z1, z2, labels)

    @staticmethod
    def _yaware_target_weights(loss_fn, z1, z2, labels):
        """ Recover the [2N, 2N] target weights used by YAwareInfoNCE.

        The loss is linear in the log-softmax matrix L:
        loss = -1/N * sum(W * L), so W = -N * d(loss)/dL. We replace L by a
        leaf tensor and read W from its gradient, without re-implementing
        the loss.
        """
        n = len(z1)
        log_probs = torch.zeros(2 * n, 2 * n, dtype=torch.float64,
                                requires_grad=True)
        with mock.patch("torch.nn.functional.log_softmax",
                        side_effect=lambda *args, **kwargs: log_probs):
            loss_fn(z1, z2, labels=labels).backward()
        return -n * log_probs.grad.numpy()

    def test_yaware_weights_normalization(self):
        """ Each anchor's target weights form a probability distribution
        (rows sum to 1), even when labels have uneven density.
        """
        torch.manual_seed(0)
        n = 6
        z1, z2 = torch.rand(n, 4), torch.rand(n, 4)
        # dense cluster at 0, isolated outlier at 10: row sums of the
        # kernel differ, so row and column normalization disagree.
        labels = torch.tensor([0., 0., 0., 0.5, 3., 10.]).reshape(-1, 1)
        loss_fn = YAwareInfoNCE(bandwidth=1.0)
        weights = self._yaware_target_weights(loss_fn, z1, z2, labels)
        assert np.allclose(np.diag(weights), 0)
        assert (weights >= 0).all()
        assert np.allclose(weights.sum(axis=1), 1), (
            f"Rows of y-Aware weights should sum to 1, got "
            f"{weights.sum(axis=1)}"
        )

    def test_eq_yaware_infonce(self):
        """ Test that YAwareInfoNCE is equal to InfoNCE when no labels are provided.
        """
        z1 = torch.rand(10, 5)
        z2 = torch.rand(10, 5)
        ya_infonce = YAwareInfoNCE()
        infonce = InfoNCE()
        loss_ya = ya_infonce(z1, z2)
        loss_inf = infonce(z1, z2)
        assert torch.allclose(loss_ya, loss_inf), (
            "YAwareInfoNCE should be equal to InfoNCE when no labels are provided, got "
            f"{loss_ya} vs {loss_inf}"
        )

    def test_dcl_bad_parameters(self):
        """Test ValueError is raised when bad values of parameters
        are used to initialise DCLLoss
        """
        with self.assertRaises(ValueError):
            DCLLoss(pos_weight_fn='string_fn')
            DCLLoss(temperature=-0.1)
    
    def test_dclw_init(self):
        """Test the initialisation of the weighting function in DCLWLoss.
        """
        loss = DCLWLoss(sigma=0.5, temperature=0.2)
        assert hasattr(loss, "pos_weight_fn")
        assert callable(loss.pos_weight_fn)
        assert loss.temperature == 0.2

    def test_dcl_dclw_forward(self):
        """Test the computation of the loss in DCLLoss and DCLWLoss.
        """
        for temperature in [0.1, 1.0, 5.0]:
            for batch_size in [1, 10]:
                for n_embedding in [1, 10]:
                    dcl = DCLLoss(temperature=temperature, pos_weight_fn=None)
                    dclw = DCLWLoss(sigma=temperature, temperature=temperature)
                    for loss in [dcl, dclw]:
                        z1 = torch.rand(batch_size, n_embedding)
                        z2 = torch.rand(batch_size, n_embedding)
                        # Perfect alignment
                        loss_low = loss(z1, z1)
                        # random alignment
                        loss_high = loss(z1, z2)
                        assert loss_low <= loss_high, (
                            f"{str(loss)} loss should be lower for aligned embeddings, "
                            f"got {loss_low} vs {loss_high}"
                        )
                        # Assert loss is correct type
                        assert isinstance(loss_high, torch.Tensor)
                        assert loss_high.dim() == 0   # scalar loss
                        assert not torch.isnan(loss_high)
                        assert not torch.isinf(loss_high)

    def test_dcl_dclw_backward(self):
        '''Test DCLLoss and DCLWLoss are differentiable.
        '''
                # Check that the loss is differentiable
        z1 = torch.randn(4, 5, requires_grad=True)
        z2 = torch.randn(4, 5, requires_grad=True)
        temperature = 0.1

        for loss_fn in [DCLLoss(temperature=temperature, pos_weight_fn=None),
                        DCLWLoss(sigma=temperature, temperature=temperature)]:
            loss = loss_fn(z1, z2)
            loss.backward()

            self.assertIsNotNone(z1.grad)
            self.assertIsNotNone(z2.grad)
            self.assertEqual(z1.grad.shape, z1.shape)
            self.assertEqual(z2.grad.shape, z2.shape)

    def test_comm(self):
        """ Test CoMM loss is computed correctly.
        """
        n_mod, batch_size, n_embedding = 2, 10, 8
        aligned = [torch.rand(batch_size, n_embedding)] * (n_mod + 1)
        z1 = [torch.rand(batch_size, n_embedding) for _ in range(n_mod + 1)]
        z2 = [torch.rand(batch_size, n_embedding) for _ in range(n_mod + 1)]
        for temperature in [0.1, 1.0, 5.0]:
            comm = CoMMLoss(temperature=temperature)
            # Perfect alignment
            loss_low = comm(aligned, aligned)["loss"]
            # random alignment
            loss_high = comm(z1, z2)["loss"]
            assert loss_low <= loss_high, (
                f"CoMM loss should be lower for aligned embeddings, "
                f"got {loss_low} vs {loss_high}"
            )
            assert loss_low >= 0, "CoMM loss should be positive."
            # With only the multimodal embedding, CoMM is InfoNCE
            loss = comm([z1[-1]], [z2[-1]])["loss"]
            infonce = InfoNCE(temperature=temperature)(z1[-1], z2[-1])
            assert torch.allclose(loss, infonce, atol=1e-5), (
                f"CoMM loss should equal InfoNCE with a single embedding, "
                f"got {loss} vs {infonce}"
            )
        # The loss is the mean of the weighted terms
        out = CoMMLoss(weights=[0.0, 0.0, 1.0])(z1, z2)
        assert torch.allclose(out["loss"], out["ssl_loss_2"] / 3)

    def test_comm_missing_modalities(self):
        """ Test CoMM loss ignores the missing modalities.
        """
        n_mod, batch_size, n_embedding = 2, 10, 8
        z1 = [torch.rand(batch_size, n_embedding) for _ in range(n_mod + 1)]
        z2 = [torch.rand(batch_size, n_embedding) for _ in range(n_mod + 1)]
        present = torch.ones(batch_size, n_mod, dtype=torch.bool)
        present[:3, 0] = False
        comm = CoMMLoss()
        loss = comm(z1, z2, present)["loss"]
        # The embeddings of the samples missing a modality are ignored
        z1_changed = [z.clone() for z in z1]
        z1_changed[0][:3] = torch.rand(3, n_embedding)
        assert torch.allclose(loss, comm(z1_changed, z2, present)["loss"])
        # The terms with less than 2 samples are skipped
        present[:, 0] = False
        present[0, 0] = True
        out = comm(z1, z2, present)
        assert "ssl_loss_0" not in out
        assert "ssl_loss_1" in out and "ssl_loss_2" in out

    def test_comm_bad_parameters(self):
        """ Test ValueError is raised when bad values of parameters
        are used in CoMMLoss
        """
        z = [torch.rand(10, 8) for _ in range(3)]
        with self.assertRaises(ValueError):
            CoMMLoss(temperature=0)
        with self.assertRaises(ValueError):
            CoMMLoss(weights=[1.0, 1.0])(z, z)
        with self.assertRaises(ValueError):
            CoMMLoss()(z, z, torch.ones(10, 3, dtype=torch.bool))
        with self.assertRaises(ValueError):
            CoMMLoss()([e[:1] for e in z], [e[:1] for e in z])


class TestDINOLoss(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def _make_loss(
        self,
        output_dim=4,
        warmup_teacher_temp=0.04,
        teacher_temp=0.07,
        warmup_teacher_temp_epochs=3,
        student_temp=0.1,
        center_momentum=0.9,
    ):
        return DINOLoss(
            output_dim=output_dim,
            warmup_teacher_temp=warmup_teacher_temp,
            teacher_temp=teacher_temp,
            warmup_teacher_temp_epochs=warmup_teacher_temp_epochs,
            student_temp=student_temp,
            center_momentum=center_momentum,
        )

    def test_temperature_warmup_schedule_and_post_warmup(self):
        warmup_epochs = 3
        warmup_start = 0.04
        warmup_end = 0.07
        loss_fn = self._make_loss(
            warmup_teacher_temp=warmup_start,
            teacher_temp=warmup_end,
            warmup_teacher_temp_epochs=warmup_epochs,
        )
        loss_fn2 = self._make_loss(
            teacher_temp=loss_fn.teacher_temp_schedule[0],
            student_temp=loss_fn.student_temp,
        )
        loss_fn2.center = loss_fn.center.clone()

        # Sanity-check schedule endpoints
        self.assertEqual(len(loss_fn.teacher_temp_schedule), warmup_epochs)
        self.assertAlmostEqual(float(loss_fn.teacher_temp_schedule[0]), warmup_start, places=7)
        self.assertAlmostEqual(float(loss_fn.teacher_temp_schedule[-1]), warmup_end, places=7)

        teacher_out = torch.randn(2, 2, 4)
        student_out = torch.randn(3, 2, 4)

        # Sanity-check warmup scheduler
        loss0 = loss_fn(teacher_out, student_out, epoch=0)
        loss1 = loss_fn2(teacher_out, student_out, epoch=0)
        loss_fn2.center = loss_fn.center.clone()
        loss2 = loss_fn2(teacher_out, student_out, epoch=3)
        loss_fn2.center = loss_fn.center.clone()
        loss3 = loss_fn2(teacher_out, student_out, epoch=4)
        self.assertTrue(torch.allclose(loss0, loss1, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(loss2, loss3, atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(loss0, loss2, atol=1e-6, rtol=1e-6))


    def test_diagonal_is_ignored_and_normalization_matches(self):
        loss_fn = self._make_loss(output_dim=4, warmup_teacher_temp_epochs=3)
        loss_fn.center.zero_()

        # Random examples with non-symmetric structures
        teacher_out = torch.tensor(
            [
                [[1.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]],
                [[0.0, 1.0, 0.0, 0.0], [0.4, 0.3, 0.2, 0.1]],
            ]
        )  # (t=2, b=2, d=4)

        student_out = torch.tensor(
            [
                [[0.3, 0.2, 0.1, 0.0], [0.0, 0.1, 0.2, 0.3]],
                [[0.0, 0.1, 0.0, 0.9], [0.9, 0.0, 0.1, 0.0]],
                [[0.2, 0.2, 0.2, 0.2], [0.4, 0.3, 0.2, 0.1]],
            ]
        )  # (s=3, b=2, d=4)

        student_out_perm = student_out[[1, 0, 2], :, :]
        teacher_out_perm = teacher_out[[1, 0], :, :]
        student_out_wrong_perm = student_out[[0, 2, 1], :, :]
        teacher_out_wrong_perm = teacher_out[[1, 0], :, :]
        loss = loss_fn(teacher_out, student_out, epoch=10)
        loss_fn.center.zero_()
        expected = loss_fn(teacher_out_perm, student_out_perm, epoch=10)
        loss_fn.center.zero_()
        unexpected = loss_fn(teacher_out_wrong_perm, student_out_wrong_perm, epoch=10)

        self.assertTrue(torch.allclose(loss, expected, atol=1e-6, rtol=1e-6))
        self.assertFalse(torch.allclose(loss, unexpected, atol=1e-6, rtol=1e-6))


    def test_center_updates_with_momentum_non_distributed(self):
        momentum = 0.9
        loss_fn = self._make_loss(output_dim=4, center_momentum=momentum)
        self.assertTrue(torch.allclose(loss_fn.center, torch.zeros_like(loss_fn.center)))

        teacher_out = torch.randn(2, 3, 4)  # (n_views, batch, dim)
        batch_center = teacher_out.mean(dim=(0, 1), keepdim=True)

        loss_fn.update_center(teacher_out)

        expected_center = (torch.zeros_like(batch_center) * momentum) + batch_center * (1 - momentum)
        self.assertTrue(torch.allclose(loss_fn.center, expected_center, atol=1e-7, rtol=0.0))

        # Second update should incorporate momentum
        teacher_out2 = torch.randn(2, 3, 4)
        batch_center2 = teacher_out2.mean(dim=(0, 1), keepdim=True)
        prev = loss_fn.center.clone()

        loss_fn.update_center(teacher_out2)
        expected2 = prev * momentum + batch_center2 * (1 - momentum)
        self.assertTrue(torch.allclose(loss_fn.center, expected2, atol=1e-7, rtol=0.0))

    def test_forward_updates_center_and_returns_scalar(self):
        loss_fn = self._make_loss(output_dim=4, center_momentum=0.5)
        teacher_out = torch.randn(2, 2, 4)
        student_out = torch.randn(3, 2, 4)

        center_before = loss_fn.center.clone()
        loss = loss_fn(teacher_out, student_out, epoch=None)

        self.assertEqual(loss.dim(), 0)  # scalar tensor
        self.assertTrue(torch.isfinite(loss).item())

        # center must change (very likely); verify it equals the update_center formula exactly
        batch_center = teacher_out.mean(dim=(0, 1), keepdim=True)
        expected_center = center_before * 0.5 + batch_center * 0.5
        self.assertTrue(torch.allclose(loss_fn.center, expected_center, atol=1e-7, rtol=0.0))

    def test_gradients_flow_to_student_and_not_to_center(self):
        loss_fn = self._make_loss(output_dim=4)
        loss_fn.center.zero_()

        teacher_out = torch.randn(2, 2, 4, requires_grad=True)
        student_out = torch.randn(3, 2, 4, requires_grad=True)

        loss = loss_fn(teacher_out, student_out, epoch=None)
        loss.backward()
        self.assertIsNotNone(student_out.grad)
        self.assertTrue(torch.isfinite(student_out.grad).all().item())
        self.assertGreater(float(student_out.grad.abs().sum()), 0.0)

        # Center is a buffer and should not accumulate grad
        self.assertFalse(loss_fn.center.requires_grad)
        self.assertIsNone(loss_fn.center.grad)


class TestIBOTPatchLoss(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        # Same teacher and student temperature: CE(t, t) = entropy(t)
        self.loss_fn = IBOTPatchLoss(
            output_dim=4, warmup_teacher_temp=0.1, teacher_temp=0.1,
            warmup_teacher_temp_epochs=1, student_temp=0.1)

    @staticmethod
    def _ce(t, s, temp=0.1):
        return -(torch.softmax(t / temp, -1)
                 * torch.log_softmax(s / temp, -1)).sum(-1)

    def test_each_image_weighs_the_same(self):
        # image 0: 1 masked patch; image 1: 3 masked patches; image 2: none
        masks = torch.tensor([[True, False, False, False],
                              [True, True, True, False],
                              [False, False, False, False]])
        t, s = torch.randn(4, 4), torch.randn(4, 4)
        ce = self._ce(t, s)
        expected = (ce[0] + ce[1:].mean()) / 3
        loss = self.loss_fn(t, s, masks, epoch=0)
        self.assertTrue(torch.allclose(loss, expected, atol=1e-6))

    def test_center_updates(self):
        masks = torch.tensor([[True, True]])
        t = torch.randn(2, 4)
        self.loss_fn(t, torch.randn(2, 4), masks)
        expected = 0.1 * t.mean(0)
        self.assertTrue(torch.allclose(self.loss_fn.center[0, 0], expected))

    def test_no_masked_patch(self):
        masks = torch.zeros(2, 3, dtype=torch.bool)
        s = torch.zeros(0, 4, requires_grad=True)
        loss = self.loss_fn(torch.zeros(0, 4), s, masks)
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.equal(self.loss_fn.center, torch.zeros(1, 1, 4)))


class TestSinkhornCentering(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_sinkhorn_knopp(self):
        """Rows sum to 1, prototypes are balanced, a constant shift of the
        logits changes nothing."""
        logits = torch.randn(64, 8) + torch.linspace(0, 2, 8)  # imbalanced
        temp = torch.tensor(0.5)
        q = sinkhorn_knopp(logits, temp, n_iter=20)
        self.assertTrue(torch.allclose(q.sum(1), torch.ones(64), atol=1e-5))
        self.assertTrue(torch.allclose(q.sum(0), torch.full((8,), 8.0),
                                       atol=1e-2))
        self.assertTrue(torch.allclose(
            sinkhorn_knopp(logits + 100, temp), sinkhorn_knopp(logits, temp),
            atol=1e-6))

    def test_dino_loss_sinkhorn(self):
        """Finite loss, no center update; iBOT uses it too."""
        dino = DINOLoss(output_dim=8, warmup_teacher_temp_epochs=1,
                        centering="sinkhorn_knopp")
        loss = dino(torch.randn(2, 4, 8), torch.randn(6, 4, 8))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(dino.center, torch.zeros(1, 1, 8)))
        ibot = IBOTPatchLoss(output_dim=8, warmup_teacher_temp_epochs=1,
                             centering="sinkhorn_knopp")
        masks = torch.tensor([[True, True, False], [False, True, False]])
        loss = ibot(torch.randn(3, 8), torch.randn(3, 8), masks)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(ibot.center, torch.zeros(1, 1, 8)))

    def test_unknown_centering(self):
        with self.assertRaises(ValueError):
            DINOLoss(output_dim=8, centering="softmax")


class TestKoLeoLoss(unittest.TestCase):
    def test_square_on_circle(self):
        # Nearest-neighbor distance on the square: sqrt(2)
        angles = torch.tensor([0.0, 0.5, 1.0, 1.5]) * torch.pi
        x = torch.stack([angles.cos(), angles.sin()], dim=1)
        self.assertAlmostEqual(
            KoLeoLoss()(x).item(), -np.log(np.sqrt(2)), places=5)

    def test_finite_with_duplicates(self):
        x = torch.randn(5, 8)
        x = torch.cat([x, x[:1]]).requires_grad_()  # duplicated feature
        loss = KoLeoLoss()(x)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x.grad).all())

class TestBetaVAELoss(unittest.TestCase):
    """ Test the Beta-VAE loss.
    """
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(4, 3)  # batch of 4, 3 features
        self.mu = torch.zeros_like(self.x)
        self.std = torch.ones_like(self.x)
        self.q = Normal(self.mu, self.std)

    def test_invalid_default_dist(self):
        with self.assertRaises(ValueError):
            BetaVAELoss(default_dist="foo")

    def test_valid_default_dist(self):
        for dist in ["normal", "laplace", "bernoulli"]:
            loss_fn = BetaVAELoss(default_dist=dist)
            self.assertIsInstance(loss_fn, BetaVAELoss)

    def test_reconstruction_normal(self):
        p = Normal(self.x, torch.ones_like(self.x))
        loss_fn = BetaVAELoss(beta=1.0, default_dist="normal")
        loss = loss_fn.reconstruction_loss(p, self.x)
        self.assertGreaterEqual(loss.item(), 0)

    def test_reconstruction_laplace(self):
        p = Laplace(self.x, torch.ones_like(self.x))
        loss_fn = BetaVAELoss(beta=1.0, default_dist="laplace")
        loss = loss_fn.reconstruction_loss(p, self.x)
        self.assertGreaterEqual(loss.item(), 0)

    def test_reconstruction_bernoulli(self):
        probs = torch.sigmoid(self.x)
        p = Bernoulli(probs=probs)
        loss_fn = BetaVAELoss(beta=1.0, default_dist="bernoulli")
        loss = loss_fn.reconstruction_loss(p, probs)
        self.assertGreaterEqual(loss.item(), 0)

    def test_reconstruction_unknown_distribution(self):
        loss_fn = BetaVAELoss()
        with self.assertRaises(TypeError):
            loss_fn.reconstruction_loss("foo", self.x)

    def test_kl_divergence_zero_for_standard_normal(self):
        q = Normal(torch.zeros_like(self.x), torch.ones_like(self.x))
        loss_fn = BetaVAELoss()
        kl = loss_fn.kl_normal_loss(q)
        self.assertAlmostEqual(kl.item(), 0.0, places=5)

    def test_kl_divergence_positive(self):
        q = Normal(2 * torch.ones_like(self.x), torch.ones_like(self.x))
        loss_fn = BetaVAELoss()
        kl = loss_fn.kl_normal_loss(q)
        self.assertGreater(kl.item(), 0.0)

    def test_call_with_distribution(self):
        p = Normal(self.x, torch.ones_like(self.x))
        loss_fn = BetaVAELoss(beta=2.0)
        out = loss_fn(self.x, p, self.q)
        self.assertIn("loss", out)
        self.assertIn("rec_loss", out)
        self.assertIn("kl_loss", out)
        self.assertAlmostEqual(
            out["loss"].item(),
            out["rec_loss"].item() + 2.0 * out["kl_loss"].item(),
            places=5,
        )

    def test_call_with_tensor_as_p(self):
        p_mean = self.x.clone()
        loss_fn = BetaVAELoss(default_dist="normal")
        out = loss_fn(self.x, p_mean, self.q)
        self.assertIsInstance(out["loss"], torch.Tensor)

    def test_parse_tensor_for_each_default(self):
        for dist in ["normal", "laplace", "bernoulli"]:
            loss_fn = BetaVAELoss(default_dist=dist)
            p = loss_fn._parse_distribution(self.x)
            self.assertTrue(
                isinstance(p, (Normal, Laplace, Bernoulli)),
                f"Expected a distribution for {dist}",
            )

    def test_parse_invalid_type(self):
        loss_fn = BetaVAELoss()
        with self.assertRaises(TypeError):
            loss_fn._parse_distribution(123)  # not a tensor or distribution


if __name__ == "__main__":
    unittest.main()
