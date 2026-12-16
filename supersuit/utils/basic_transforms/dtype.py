import numpy as np

from . import convert_box


def check_param(obs_space, new_dtype):
    np.dtype(new_dtype)  # type argument must be convertible to a numpy dtype


def change_obs_space(obs_space, param):
    return convert_box(lambda obs: change_observation(obs, obs_space, param), obs_space)


def change_observation(obs, obs_space, new_dtype):
    new_dtype = np.dtype(new_dtype)
    if np.issubdtype(new_dtype, np.integer) and np.issubdtype(obs.dtype, np.floating):
        # NumPy casts both infinities to the same value for signed integers.
        # Keep unbounded Box endpoints ordered when changing to an integer dtype.
        limits = np.iinfo(new_dtype)
        negative_inf = np.isneginf(obs)
        positive_inf = np.isposinf(obs)
        converted = np.where(negative_inf | positive_inf, 0, obs).astype(new_dtype)
        np.copyto(converted, new_dtype.type(limits.min), where=negative_inf)
        np.copyto(converted, new_dtype.type(limits.max), where=positive_inf)
        return converted
    return obs.astype(new_dtype)
