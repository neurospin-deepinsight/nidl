.. _pretrained_models:

=================
Pretrained Models
=================

nidl gives access to models pretrained on large neuroimaging cohorts, ready
to be used as frozen feature extractors or fine-tuned on your own data. As in
the `transformers <https://huggingface.co/docs/transformers>`_ library, each
model is published on the Hugging Face Hub with:

- a ``config.yaml`` that fully describes the nidl estimator, its parameters
  and its encoder, and its weights in ``model.safetensors``;
- a ``preprocessor_config.yaml`` that describes the preprocessing its weights
  expect.

Loading a model thus gives the exact architecture of its original
implementation and the preprocessing of its inputs.

The models currently available are published models, ported to nidl and
validated against their original code. They are faithful to their papers,
with their own pretraining data and preprocessing.


Quick start
-----------

Install the dependencies with ``pip install nidl[hub]``, then:

.. code-block:: python

    from torch.utils.data import DataLoader
    from nidl.estimators.ssl import SimCLR
    from nidl.transforms import Transform

    model = SimCLR.from_pretrained("nidl-neurospin/brainiac-vit-b")
    # Give the parameters depending on your data, if any
    preprocess = Transform.from_pretrained("nidl-neurospin/brainiac-vit-b")

    loader = DataLoader([preprocess(volume) for volume in volumes], batch_size=4)
    features = model.transform(loader)  # frozen features
    # or fine-tune it: model.fit(train_loader)

:meth:`Transform.from_pretrained <nidl.utils.hub.HubMixin.from_pretrained>`
returns the transform reproducing the preprocessing of the original code. The
parameters that depend on your data, such as the orientation of the volumes,
are not saved and must be given to it: see each model below for the expected
input. See :ref:`sphx_glr_auto_examples_plot_pretrained_openbhb.py` for a
complete pipeline on OpenBHB.


Available models
----------------

.. pretrained-models::
   :family: published
   :view: table

All the repositories belong to the `nidl-neurospin
<https://huggingface.co/nidl-neurospin>`_ organization. :fas:`lock` The
weights are gated: request access on the model page of their authors first.
Click on a model for its pretraining data, expected input, license and
citation.

.. pretrained-models::
   :family: published
   :view: cards


Brain age on OpenBHB
--------------------

To illustrate the use of these models, the age of the participants of
:class:`~nidl.datasets.OpenBHB` is predicted from their frozen features. 
Here, models were pretrained on different data and with different
preprocessings so this comparison is biased but offers a first idea of their
performance.

.. pretrained-models::
   :family: published
   :view: openbhb

.. image:: images/plot_pretrained_openbhb_age.png
   :alt: True and predicted ages of the OpenBHB test participants, for each
         pretrained model.


Add a model
-----------

A pretrained model is a folder, or a Hugging Face repository, holding a
``config.yaml`` file with the parameters given to the constructor of the
estimator, a ``model.safetensors`` file with its weights and a
``preprocessor_config.yaml`` file describing its preprocessing. Both are
`Hydra <https://hydra.cc>`_ configurations. See
:class:`~nidl.estimators.BaseEstimator` and :mod:`nidl.utils.hub` for the
details of the format. A local folder is loaded like a repository, with
``SimCLR.from_pretrained("path/to/folder")``.

For weights published elsewhere that cannot be redistributed, implement an
:class:`~nidl.estimators.external.ExternalWeights` converter.


Licenses and access
-------------------

The weights keep the license of their authors, given above and in the model
card of each repository: check it before using a model, in particular for
commercial or clinical use. Weights that cannot be redistributed, such as the
Neuro-JEPA ones, are downloaded from the repository of their authors, at the
commit validated with nidl, and only renamed when loading. The nidl
repositories then only hold their configuration, see
:class:`~nidl.estimators.external.ExternalWeights`.