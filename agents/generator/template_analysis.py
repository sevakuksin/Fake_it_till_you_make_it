import numpy as np


def analyze(fakes: dict, p_fake: dict) -> None:
    """Inspect your own generated samples and the discriminator's verdict on each one.

    fakes:  {version: array (m, 100, 2)}: the test fakes that each of your scored generator
            versions produced in its latest evaluation, oldest version first.
    p_fake: {version: array (m,)}: the discriminator's probability that each of those samples
            is fake (higher = more obviously fake). Different versions may have been scored
            by different discriminator versions.
    No real data is available. Print what you want to learn; the printed text is shown to
    you when you write your next generator.
    """
    # Agent-generated analysis goes here.
    raise NotImplementedError("Provide the analysis")
