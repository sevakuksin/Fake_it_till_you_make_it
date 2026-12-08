import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

FloatArray = NDArray[np.float64]


def _samples(value: object, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (100, 2) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite samples with shape (n, 100, 2)")
    return array


class Inputs(BaseModel):
    """values: unlabelled batch to score. train_values/train_labels: a labelled
    training set (0 = real, 1 = fake from the current generator) that D may fit on.
    The training set is disjoint from the real samples in values."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    values: FloatArray
    train_values: FloatArray
    train_labels: FloatArray

    @field_validator("values", mode="before")
    @classmethod
    def as_values(cls, value: object) -> FloatArray:
        return _samples(value, "values")

    @field_validator("train_values", mode="before")
    @classmethod
    def as_train_values(cls, value: object) -> FloatArray:
        return _samples(value, "train_values")

    @field_validator("train_labels", mode="before")
    @classmethod
    def as_labels(cls, value: object) -> FloatArray:
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 1 or not np.all((array == 0) | (array == 1)):
            raise ValueError("train_labels must be a 1-D array of 0 (real) / 1 (fake)")
        return array

    @model_validator(mode="after")
    def matching_lengths(self):
        if len(self.train_values) != len(self.train_labels):
            raise ValueError("train_values and train_labels must have the same length")
        return self


class Outputs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    total: FloatArray

    @field_validator("total", mode="before")
    @classmethod
    def validate_probabilities(cls, value: object) -> FloatArray:
        array = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(array) & (array >= 0) & (array <= 1)):
            raise ValueError("Output values must be finite floats between 0 and 1")
        return array


def _discriminate(values: FloatArray, train_values: FloatArray, train_labels: FloatArray) -> FloatArray:
    """Fit on (train_values, train_labels) if useful; return P(fake) per sample in values, shape (n,)."""
    # Agent-generated implementation goes here.
    raise NotImplementedError("Provide the discriminator implementation")


def run(inputs: Inputs) -> Outputs:
    """Validate the discriminator's output range and shape."""
    probabilities = _discriminate(inputs.values, inputs.train_values, inputs.train_labels)
    if probabilities is None:
        raise ValueError("_discriminate returned None: the submitted body must end with "
                         "`return p`, where p is an array of shape (n,) with values in [0, 1]")
    outputs = Outputs(total=probabilities)
    expected_shape = (inputs.values.shape[0],)
    if outputs.total.shape != expected_shape:
        raise ValueError(
            f"Output shape {outputs.total.shape} must match "
            f"one probability per sample: {expected_shape}"
        )
    return outputs
