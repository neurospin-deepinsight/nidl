##########################################################################
# NSAp - Copyright (C) CEA, 2025
# Distributed under the terms of the CeCILL-B license, as published by
# the CEA-CNRS-INRIA. Refer to the LICENSE file or to
# http://www.cecill.info/licences/Licence_CeCILL-B_V1-en.html
# for details.
##########################################################################

from __future__ import annotations

import torch.nn.functional as func
from torch import Tensor

from .dino import DINOLoss


class IBOTPatchLoss(DINOLoss):
    r"""iBOT masked-patch loss [1]_, as in DINOv2 [2]_.

    Some patches of the student input are masked, and the student must
    predict the teacher output (computed on the unmasked input) at these
    patches. The loss is the cross-entropy between the teacher and student
    probabilities at the masked patches, averaged over the masked patches of
    each image, then over the images:

    .. math::
        \mathcal{L}_{iBOT} = - \frac{1}{B} \sum_{b=1}^{B}
        \frac{1}{|M_b|} \sum_{i \in M_b}
        \sum_{k} p^t_{b,i,k} \log p^s_{b,i,k}

    where :math:`B` is the number of images, :math:`M_b` the set of masked
    patches of image :math:`b` (images without masked patch do not
    contribute to the sum), and :math:`p^t` and :math:`p^s` the teacher and
    student probabilities, computed as in :class:`DINOLoss` (teacher
    temperature warmup, centering or Sinkhorn-Knopp normalization).

    Parameters
    ----------
    output_dim: int, default=4096
        Dimension of the model output (number of prototypes).
    warmup_teacher_temp: float, default=0.04
        Initial temperature for the teacher network.
    teacher_temp: float, default=0.07
        Final temperature for the teacher network.
    warmup_teacher_temp_epochs: int, default=30
        Number of epochs for the warmup phase of the teacher temperature.
    student_temp: float, default=0.1
        Temperature for the student network.
    center_momentum: float, default=0.9
        Momentum term for the center calculation.
    centering: {"centering", "sinkhorn_knopp"}, default="centering"
        Normalization of the teacher outputs (see :class:`DINOLoss`).

    Examples
    --------
    >>> loss_fn = IBOTPatchLoss(128, centering="sinkhorn_knopp")
    >>> # masks: (n_images, n_patches), True for the masked patches
    >>> teacher_out = teacher_head(teacher(images)[masks])
    >>> student_out = student_head(student(images, masks)[masks])
    >>> loss = loss_fn(teacher_out, student_out, masks)

    References
    ----------
    .. [1] Zhou, J., et al., "iBOT: Image BERT Pre-Training with Online
           Tokenizer." ICLR, 2022. https://arxiv.org/abs/2111.07832
    .. [2] Oquab, M., et al., "DINOv2: Learning Robust Visual Features
           without Supervision." TMLR, 2024. https://arxiv.org/abs/2304.07193
    """

    def forward(
        self,
        teacher_out: Tensor,
        student_out: Tensor,
        masks: Tensor,
        epoch: int | None = None,
    ) -> Tensor:
        """Compute the loss and update the center (if `centering` is
        "centering").

        Parameters
        ----------
        teacher_out: torch.Tensor of shape (n_masked, n_features)
            Teacher outputs at the masked patches, with ``n_masked =
            masks.sum()``, in the order given by ``tokens[masks]``.
        student_out: torch.Tensor of shape (n_masked, n_features)
            Student outputs at the masked patches, in the same order.
        masks: torch.Tensor of shape (n_images, n_patches)
            Boolean masks (True = masked patch).
        epoch: int or None, default=None
            The current epoch used to set the teacher temperature.
            If None, the final `teacher_temp` is used.

        Returns
        -------
        loss: torch.Tensor
            The iBOT loss (scalar). Zero if there is no masked patch.
        """
        if teacher_out.numel() == 0:  # no masked patch
            return student_out.sum() * 0.0
        t_out = self._teacher_probs(teacher_out, epoch)
        s_out = func.log_softmax(student_out / self.student_temp, dim=-1)
        # Each image weighs the same
        weight = 1 / masks.sum(dim=-1, keepdim=True).clamp(min=1)
        weight = weight.expand_as(masks)[masks]
        loss = -((t_out * s_out).sum(dim=-1) * weight).sum() / len(masks)
        self.update_center(teacher_out[None])
        return loss
