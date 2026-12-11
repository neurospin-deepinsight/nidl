:mod:`nidl.estimators`: Available estimators
============================================

.. automodule:: nidl.estimators
   :no-members:
   :no-inherited-members:

.. No relevant user manual section yet.


Introduction
------------

An estimator is an object that fits a model based on some 
training data and is capable of inferring some properties on new data. It can
be, a classifier, a clustering algorithm, a regressor or a transformer (in the
"scikit-learn" sense). All estimators implement a ``fit`` method. Behind the hood,
it inherits from a ``pytorch_lightning.LightningModule``, and thus
benefits from all the features of the ``pytorch_lightning`` library:

- Distributed multi-GPU training
- Logging and visualization
- Clear organization of the training and evaluation code
- Automatic checkpointing and early stopping
- Callback logic


Instanciation
.............

The estimator :meth:`~BaseEstimator.__init__` method might accept
constants as arguments that
determine the estimator's behavior (like the hyperparameters and training
settings). It should not, however, take the actual training data as an
argument, as this is left to the :meth:`~BaseEstimator.fit` method.


Fitting
.......

The next thing you will probably want to do is to estimate some parameters
in the model. This is implemented in the :meth:`~BaseEstimator.fit` method,
and it's where the training happens.

The :meth:`~BaseEstimator.fit` method takes the following training data
as arguments:

================ ======================================================
Parameters
================ ======================================================
train_dataloader torch DataLoader [(n_samples, \*)]

val_dataloader   torch DataLoader [(n_samples, \*)]
================ ======================================================

Build as a ``LightningModule``, the :meth:`~BaseEstimator.fit` method gets
organized under a :meth:`~BaseEstimator.training_step` and
:meth:`~BaseEstimator.validation_step` methods.


Estimator types
...............

The proposed types of estimators are transformers, classifiers, regressors,
and clustering algorithms.

**Transformers** inherit from :class:`~base.TransformerMixin`, and implement a
:meth:`~BaseEstimator.transform` method. These are estimators which take the
input, and transform it in some way. Note that they should never change the
number of input samples, and the output of transform should correspond to its
input samples in the same given order.

**Regressors** inherit from :class:`~base.RegressorMixin`, and implement a
:meth:`~BaseEstimator.predict()` method returning the values assigned to
newly given samples. In this case the training data must returns two tensors.

**Classifiers** inherit from :class:`~base.ClassifierMixin`, and implement a
:meth:`~BaseEstimator.predict()` method returning the labels assigned to
newly given samples. In this case the training data must returns two tensors.

**Clustering** inherit from :class:`~base.ClusterMixin`, and implement a
:meth:`~BaseEstimator.predict()` method returning the labels assigned to
newly given samples. In this case the training data must returns two tensors.

Build as a ``LightningModule``, the :meth:`~BaseEstimator.transform` and the
:meth:`~BaseEstimator.predict` method gets organized under a the
:meth:`~BaseEstimator.transform_step` and
the :meth:`~BaseEstimator.predict_step` methods.


Base Classes
------------

Base classes for all nidl estimators.

.. currentmodule:: nidl.estimators

.. autosummary::
   :toctree: generated/
   :template: class.rst

    BaseEstimator
    ClassifierMixin
    ClusterMixin
    RegressorMixin
    TransformerMixin

.. autoclasstree:: nidl.estimators
   :strict:
   :align: center


Self-Supervised Learning
------------------------

Self-supervised learning embedding estimators.


Embedding estimators
....................

.. currentmodule:: nidl.estimators.ssl

.. autosummary::
   :toctree: generated/
   :template: class.rst

    SimCLR
    DCL
    YAwareContrastiveLearning
    BarlowTwins
    DINO
    DINOv2
    IJEPA
    NeuroJEPA

.. autoclasstree:: nidl.estimators.ssl
   :strict:
   :align: center

See :doc:`losses` and :doc:`projection_heads` for the losses and projection
heads used by these estimators.


Multimodal embedding estimators
...............................

Self-supervised learning embedding estimators learning a joint representation
of several modalities, possibly missing for some samples. Their batches are
built with :func:`~nidl.utils.data_parsing.collate_multimodal`.

.. currentmodule:: nidl.estimators.ssl

.. autosummary::
   :toctree: generated/
   :template: class.rst

    CoMM

.. currentmodule:: nidl.utils.data_parsing

.. autosummary::
   :toctree: generated/
   :template: function.rst

    collate_multimodal


Pretrained weights
------------------

All estimators inherit from :class:`~nidl.utils.hub.HubMixin`: they can be
saved, shared on the Hugging Face Hub and instantiated with published
weights, as in `transformers <https://huggingface.co/docs/transformers>`_.
The preprocessing of their inputs is shared in the same repository, and
loaded with the same method of :class:`~nidl.transforms.transforms.Transform`:

.. code-block:: python

    from nidl.estimators.ssl import SimCLR
    from nidl.transforms import Transform

    model = SimCLR.from_pretrained("nidl-neurospin/brainiac-vit-b")
    transform = Transform.from_pretrained("nidl-neurospin/brainiac-vit-b")

A published estimator is a folder, or a Hub repository, holding its weights
in ``model.safetensors`` and its configuration in ``config.yaml``: the
parameters given to its constructor, its encoder included (see
:class:`~nidl.utils.config.ConfigMixin`). Save your own estimators with
:meth:`~nidl.utils.hub.HubMixin.save_pretrained` or
:meth:`~nidl.utils.hub.HubMixin.push_to_hub`. Install the
dependencies with ``pip install nidl[hub]``.

The available models, their expected inputs and licenses are listed in
:ref:`pretrained_models`.

.. currentmodule:: nidl.utils

.. autosummary::
   :toctree: generated/
   :template: class.rst

    hub.HubMixin
    config.ConfigMixin

.. autosummary::
   :toctree: generated/
   :template: function.rst

    hub.save_pretrained
    hub.push_to_hub
    config.get_config
    config.instantiate
    config.check_config

.. currentmodule:: nidl.estimators

.. autosummary::
   :toctree: generated/
   :template: class.rst

    external.ExternalWeights
    external.NeuroJEPAWeights


Probing estimators
------------------

Probing estimators, which are used to evaluate the quality of the representations
learned by an embedding estimator.

.. currentmodule:: nidl.estimators.probes

.. autosummary::
   :toctree: generated/
   :template: class.rst

    ModelProbing

Autoencoders
------------

Autoencoder estimators and losses.

Embedding estimators
....................

.. currentmodule:: nidl.estimators.autoencoders

.. autosummary::
   :toctree: generated/
   :template: class.rst

    VAE

.. autoclasstree:: nidl.estimators.autoencoders
   :strict:
   :align: center

See :doc:`losses` for the losses used by these estimators.


Dummy estimator
---------------

A dummy estimator that does not perform any training. This can be useful for testing purposes.

.. currentmodule:: nidl.estimators.dummy

.. autosummary::
   :toctree: generated/
   :template: class.rst

    DummyEmbeddingEstimator