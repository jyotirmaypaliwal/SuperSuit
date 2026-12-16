from test.env_versions import knights_archers_zombies

import numpy as np

from supersuit import vectorize_aec_env_v0


def recursive_equal(info1, info2):
    if info1 == info2:
        return True
    return False


def test_identical():
    n_envs = 2
    env1 = vectorize_aec_env_v0(knights_archers_zombies.env(max_cycles=8), n_envs)
    env2 = vectorize_aec_env_v0(
        knights_archers_zombies.env(max_cycles=8), n_envs, num_cpus=1
    )
    env1.reset(seed=42)
    env2.reset(seed=42)

    def policy(obs, agent):
        return [env1.action_space(agent).sample() for i in range(env1.num_envs)]

    envs_done = 0
    for agent in env1.agent_iter(256):
        assert env1.agent_selection == env2.agent_selection
        (
            obs1,
            _,
            agent_term1,
            agent_trunc1,
            env_term1,
            env_trunc1,
            agent_passes1,
            infos1,
        ) = env1.last()
        (
            obs2,
            _,
            agent_term2,
            agent_trunc2,
            env_term2,
            env_trunc2,
            agent_passes2,
            infos2,
        ) = env2.last()
        assert np.all(np.equal(obs1, obs2))
        assert np.all(np.equal(agent_term1, agent_term2))
        assert np.all(np.equal(agent_trunc1, agent_trunc2))
        assert np.all(np.equal(agent_passes1, agent_passes2))
        assert np.all(np.equal(env_term1, env_term2))
        assert np.all(np.equal(env_trunc1, env_trunc2))
        assert np.all(np.equal(obs1, obs2))
        assert all(
            np.all(np.equal(r1, r2))
            for r1, r2 in zip(env1.rewards.values(), env2.rewards.values())
        )
        assert recursive_equal(infos1, infos2)
        actions = policy(obs1, agent)
        env1.step(actions)
        env2.step(actions)
        np.testing.assert_array_equal(env1.envs_dones, env2.envs_dones)
        envs_done += np.count_nonzero(env1.envs_dones)
        if envs_done >= n_envs + 1:
            break
    assert envs_done >= n_envs + 1
