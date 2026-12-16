import pytest

pytest.importorskip("air_hockey_challenge")
torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")

from boonta.environments.air_hockey import Simulator  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)

NUM_ENVS = 128


@pytest.fixture(scope="module")
def pair():
    from air_hockey_challenge.framework import make_challenge_env

    env = make_challenge_env("tournament", num_envs=NUM_ENVS, device="cuda:0")
    env.reset(seed=0)
    base = env.base_env
    (term,) = base.action_manager._terms.values()
    simulator = Simulator(
        base.sim.mj_model,
        term._inverse_dynamics.mj_model,
        NUM_ENVS,
        nconmax=base.sim.cfg.nconmax,
        njmax=base.sim.cfg.njmax,
    )
    base.sim.cfg.apply_wp_opt(simulator.model.opt)
    simulator.capture()
    yield env, term, simulator
    env.close()


def _arms(first, second):
    return wp.from_torch(torch.stack((first, second), 1).flatten(0, 1).contiguous())


def _copy(env, term, simulator):
    term.finalize_joint_velocity_filter()
    data = env.base_env.sim.wp_data
    for name in ("qpos", "qvel", "qacc_warmstart", "time", "ctrl"):
        wp.copy(getattr(simulator.data, name), getattr(data, name))
    for name, (first, second) in {
        "previous_pos": ("_prev_pos_1", "_prev_pos_2"),
        "previous_vel": ("_prev_vel_1", "_prev_vel_2"),
        "previous_acc": ("_prev_acc_1", "_prev_acc_2"),
        "command_pos": ("_prev_cmd_pos_1", "_prev_cmd_pos_2"),
        "integral_error": ("_i_error_1", "_i_error_2"),
        "filtered_vel": ("_filtered_joint_vel_1", "_filtered_joint_vel_2"),
    }.items():
        wp.copy(
            getattr(simulator, name), _arms(getattr(term, first), getattr(term, second))
        )
    for name, (first, second) in {
        "filtered_universal": ("_filtered_u_vel_1", "_filtered_u_vel_2"),
        "previous_universal": ("_prev_u_pos_1", "_prev_u_pos_2"),
    }.items():
        stacked = torch.stack(
            (getattr(term, first), getattr(term, second)), 1
        ).contiguous()
        wp.copy(getattr(simulator, name), wp.from_torch(stacked))


def test_one_control_step_matches_the_challenge_simulator(pair):
    env, term, simulator = pair
    data = env.base_env.sim.wp_data
    generator = torch.Generator(device="cuda:0").manual_seed(0)
    contacts = 0
    for _ in range(10):
        qvel = wp.to_torch(data.qvel)
        qvel[:, 18:20] = 3.0 * torch.randn(
            (NUM_ENVS, 2), device="cuda:0", generator=generator
        )
        qpos = wp.to_torch(data.qpos)
        joints = torch.cat([qpos[:, 0:7], qpos[:, 9:16]], 1)
        target = joints + 0.3 * torch.randn(
            joints.shape, device="cuda:0", generator=generator
        )
        speed = torch.randn(joints.shape, device="cuda:0", generator=generator)
        action = torch.cat(
            [target[:, :7], speed[:, :7], target[:, 7:], speed[:, 7:]], 1
        )
        before = qvel[:, 18:20].clone()

        _copy(env, term, simulator)
        wp.copy(
            simulator.action,
            wp.from_torch(action.reshape(2 * NUM_ENVS, 2, 7).contiguous()),
        )
        simulator.step()
        _, _, terminated, truncated, _ = env.step_encoded(action)
        wp.synchronize()

        theirs = wp.to_torch(data.qpos), wp.to_torch(data.qvel)
        ours = wp.to_torch(simulator.data.qpos), wp.to_torch(simulator.data.qvel)
        position_error, velocity_error = (
            (a - b).abs().max().item() for a, b in zip(theirs, ours)
        )
        assert position_error < 1e-4
        assert velocity_error < 1e-2
        contacts += int(((theirs[1][:, 18:20] - before).norm(dim=1) > 0.05).sum())

        done = terminated | truncated
        if done.any():
            env.reset(env_ids=torch.nonzero(done).flatten())
    assert contacts > 0
