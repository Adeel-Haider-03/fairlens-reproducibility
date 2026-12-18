"""Unmodified pinned AIF360 NN/ADB, in isolated CPU graphs and sessions."""

from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import inspect
import io

import numpy as np

from research.methods.aif_bridge import GROUP, make_binary_dataset
from research.methods.base import PredictionOutput, check_seed


class NeuralPredictor:
    def predict(self, X, groups, prediction_seed=3000):
        check_seed(prediction_seed, "prediction_seed")
        if self.closed:
            raise RuntimeError("Neural session is closed")
        dataset = make_binary_dataset(X, np.zeros(len(X), dtype=int), groups, self.feature_names)
        state = np.random.get_state()
        try:
            with self.graph.as_default():
                result = self.estimator.predict(dataset)
        finally:
            np.random.set_state(state)
        scores = result.scores.ravel().copy()
        # The controlled protocol declares >= 0.5; the original AIF360 adapter
        # uses > 0.5. Keep the library decisions as an explicit diagnostic.
        return PredictionOutput((scores >= 0.5).astype(int), scores, "outcome_probability",
                                {"library_labels": result.labels.ravel().astype(int)}).validate(len(X))

    def close(self):
        if not self.closed:
            self.session.close()
            self.closed = True


def fit_neural(X, y, groups, *, feature_names, training_seed, debias=True,
               threads=6, params=None, sample_weights=None):
    """Fit NN or ADB, without a base estimator or weight-resampling side effect.

    Nonunit weights are accepted only to execute the F06 invariance audit; the
    upstream loss is unweighted. RRS/URS callers must actually sample rows and
    pass unit weights. Small fixture recipes remain distinct from paper recipes.
    """
    seed = check_seed(training_seed, "training_seed")
    if type(threads) is not int or threads < 1 or type(debias) is not bool:
        raise ValueError("threads must be positive and debias must be boolean")
    if importlib.metadata.version("aif360") != "0.6.1":
        raise RuntimeError("Neural adapter is verified only for aif360==0.6.1")
    import tensorflow as tf
    from aif360.algorithms.inprocessing.adversarial_debiasing import AdversarialDebiasing

    if tf.__version__ != "2.15.1":
        raise RuntimeError("Neural adapter is verified only for TensorFlow 2.15.1")
    recipe = {"num_epochs": 50, "batch_size": 256, "classifier_num_hidden_units": 200,
              "adversary_loss_weight": 0.1}
    unknown = set(params or {}) - set(recipe)
    if unknown:
        raise ValueError(f"Unknown neural parameters: {sorted(unknown)}")
    recipe.update(params or {})
    for key in ("num_epochs", "batch_size", "classifier_num_hidden_units"):
        if type(recipe[key]) is not int or recipe[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(recipe["adversary_loss_weight"]) or recipe["adversary_loss_weight"] < 0:
        raise ValueError("adversary_loss_weight must be finite and nonnegative")
    dataset = make_binary_dataset(X, y, groups, feature_names, sample_weights)
    if len(X) < recipe["batch_size"]:
        raise ValueError("Pinned AIF360 would perform zero updates: training rows < batch_size")
    if set(np.asarray(y)) != {0, 1} or set(np.asarray(groups)) != {0, 1}:
        raise ValueError("Neural fitting requires both labels and groups")
    model = NeuralPredictor()
    model.feature_names = tuple(feature_names)
    model.graph = tf.Graph()
    model.closed = False
    config = tf.compat.v1.ConfigProto(
        intra_op_parallelism_threads=threads, inter_op_parallelism_threads=1,
        device_count={"GPU": 0},
    )
    model.session = tf.compat.v1.Session(graph=model.graph, config=config)
    output = io.StringIO()
    state = np.random.get_state()
    try:
        with model.graph.as_default():
            tf.compat.v1.set_random_seed(seed)
            model.estimator = AdversarialDebiasing(
                unprivileged_groups=[{GROUP: 0}], privileged_groups=[{GROUP: 1}],
                scope_name="fairlens_neural", sess=model.session, seed=seed,
                debias=debias, **recipe,
            )
            with redirect_stdout(output):
                model.estimator.fit(dataset)
    except BaseException:
        model.close()
        raise
    finally:
        np.random.set_state(state)
    model.resolved_params = {
        **recipe, "debias": debias, "training_seed": seed, "threads": threads,
        "device": "CPU", "learning_rate": {"initial": 0.001, "decay_steps": 1000,
        "decay_rate": 0.96, "staircase": True}, "decision_threshold": 0.5,
        "decision_comparison": ">=", "optimizer": "pinned AIF360 Adam",
    }
    model.diagnostics = {
        "aif360_version": "0.6.1", "tensorflow_version": tf.__version__,
        "implementation_sha256": hashlib.sha256(inspect.getsource(AdversarialDebiasing).encode()).hexdigest(),
        "actual_feature_names": list(model.feature_names), "actual_feature_count": dataset.features.shape[1],
        "protected_metadata_count": dataset.protected_attributes.shape[1],
        "instance_weights_consumed": False, "weights_nonunit_supplied": bool(np.any(dataset.instance_weights != 1)),
        "batches_per_epoch": len(X) // recipe["batch_size"],
        "optimizer_steps": recipe["num_epochs"] * (len(X) // recipe["batch_size"]),
        "rows_omitted_per_epoch": len(X) % recipe["batch_size"],
        "remainder_behavior": "Pinned source shuffles each epoch then omits its incomplete final batch",
        "fit_log": output.getvalue(),
        "loss_logging": "Upstream sampled batch losses printed to six decimals; not a complete epoch-loss trace",
        "prediction_randomness": "None; dropout disabled; upstream NumPy reseed restored after each call",
    }
    return model
