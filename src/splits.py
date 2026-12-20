"""Subject-wise folds. Every model must use these, so that results are comparable."""

import numpy as np

N_FOLDS = 5
SEED = 42


def subject_folds(subjects, n_folds=N_FOLDS, seed=SEED):
    """Yield (train, test) boolean masks; no subject is in both.

    Depends only on the set of subject names, not on epoch order.
    """
    subjects = np.asarray(subjects)
    names = np.random.default_rng(seed).permutation(np.unique(subjects))
    for held_out in np.array_split(names, n_folds):
        test = np.isin(subjects, held_out)
        yield ~test, test
