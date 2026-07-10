from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SPRING_JUMP_PATH = (
    REPO_ROOT / "source" / "himloco_lab" / "himloco_lab" / "tasks" / "locomotion" / "mdp" / "spring_jump.py"
)


def _load_spring_jump(monkeypatch):
    isaaclab = types.ModuleType("isaaclab")
    isaaclab_assets = types.ModuleType("isaaclab.assets")
    isaaclab_managers = types.ModuleType("isaaclab.managers")
    isaaclab_sensors = types.ModuleType("isaaclab.sensors")
    isaaclab_utils = types.ModuleType("isaaclab.utils")
    isaaclab_math = types.ModuleType("isaaclab.utils.math")

    isaaclab_assets.Articulation = object
    isaaclab_assets.RigidObject = object
    isaaclab_managers.SceneEntityCfg = lambda name="robot", **kwargs: SimpleNamespace(name=name, **kwargs)
    isaaclab_sensors.ContactSensor = object
    isaaclab_math.quat_apply_inverse = lambda quat, vec: vec

    for name, module in {
        "isaaclab": isaaclab,
        "isaaclab.assets": isaaclab_assets,
        "isaaclab.managers": isaaclab_managers,
        "isaaclab.sensors": isaaclab_sensors,
        "isaaclab.utils": isaaclab_utils,
        "isaaclab.utils.math": isaaclab_math,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("uika_takeoff_spring_jump_under_test", SPRING_JUMP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Scene(dict):
    @property
    def sensors(self):
        return self["sensors"]


class _Asset:
    def __init__(self, z: float = 0.23, vz: float = 0.0):
        self.device = torch.device("cpu")
        self.data = SimpleNamespace(
            root_pos_w=torch.tensor([[0.0, 0.0, z]]),
            root_lin_vel_w=torch.tensor([[0.0, 0.0, vz]]),
            root_lin_vel_b=torch.tensor([[0.0, 0.0, vz]]),
            root_ang_vel_w=torch.zeros(1, 3),
            projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]),
        )
        self.velocity_writes: list[tuple[torch.Tensor, torch.Tensor]] = []

    def write_root_velocity_to_sim(self, velocity: torch.Tensor, env_ids: torch.Tensor):
        self.velocity_writes.append((velocity.clone(), env_ids.clone()))


class _CommandManager:
    def __init__(self, jump_flag: float):
        self.command = torch.tensor([[jump_flag]])

    def get_command(self, _name: str):
        return self.command


def _make_env(*, jump_flag: float = 0.0, contact: bool = True, z: float = 0.23, vz: float = 0.0):
    asset = _Asset(z=z, vz=vz)
    forces = torch.zeros(1, 2, 4, 3)
    if contact:
        forces[..., 2] = 10.0
    sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w_history=forces))
    env = SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        step_dt=0.02,
        episode_length_buf=torch.tensor([0]),
        common_step_counter=0,
        command_manager=_CommandManager(jump_flag),
        scene=_Scene(robot=asset, sensors={"contact_forces": sensor}),
    )
    sensor_cfg = SimpleNamespace(name="contact_forces", body_ids=[0, 1, 2, 3])
    asset_cfg = SimpleNamespace(name="robot")
    return env, asset, sensor_cfg, asset_cfg


def test_reward_state_update_never_applies_training_push(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, asset, sensor_cfg, asset_cfg = _make_env(jump_flag=1.0, contact=True, vz=1.0)
    monkeypatch.setattr(spring_jump.torch, "rand", lambda *args, **kwargs: torch.zeros(*args, **kwargs))

    spring_jump.line_z(env, "base_velocity", sensor_cfg, asset_cfg)

    assert asset.velocity_writes == []


def test_push_event_is_the_only_push_owner_and_samples_once(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    monkeypatch.setattr(spring_jump.torch, "rand", lambda *args, **kwargs: torch.zeros(*args, **kwargs))

    play_env, play_asset, sensor_cfg, asset_cfg = _make_env(jump_flag=1.0, contact=True)
    spring_jump.spring_jump_push_event(
        play_env,
        None,
        "base_velocity",
        sensor_cfg,
        asset_cfg,
        push_initial_prob=0.0,
    )
    assert play_asset.velocity_writes == []

    train_env, train_asset, sensor_cfg, asset_cfg = _make_env(jump_flag=1.0, contact=True)
    spring_jump.spring_jump_push_event(
        train_env,
        None,
        "base_velocity",
        sensor_cfg,
        asset_cfg,
        push_initial_prob=1.0,
    )
    spring_jump.spring_jump_push_event(
        train_env,
        None,
        "base_velocity",
        sensor_cfg,
        asset_cfg,
        push_initial_prob=1.0,
    )
    assert len(train_asset.velocity_writes) == 1


def test_push_event_handles_flag_rise_after_reward_consumes_fresh_step(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    monkeypatch.setattr(spring_jump.torch, "rand", lambda *args, **kwargs: torch.zeros(*args, **kwargs))
    env, asset, sensor_cfg, asset_cfg = _make_env(jump_flag=0.0, contact=True)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)

    spring_jump.line_z(env, "base_velocity", sensor_cfg, asset_cfg)
    env.command_manager.command[:, 0] = 1.0
    spring_jump.spring_jump_push_event(
        env,
        None,
        "base_velocity",
        sensor_cfg,
        asset_cfg,
        push_initial_prob=1.0,
    )

    assert env._sj_takeoff_ready.item()
    assert len(asset.velocity_writes) == 1


def test_max_height_starts_accumulating_only_after_jump_flag(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, asset, sensor_cfg, asset_cfg = _make_env(jump_flag=0.0, contact=True, z=0.23)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)
    asset.data.root_pos_w[:, 2] = 0.60

    spring_jump.spring_jump_update(env, "base_velocity", sensor_cfg, asset_cfg)

    torch.testing.assert_close(env._sj_max_height, torch.tensor([0.23]))

    env.command_manager.command[:, 0] = 1.0
    env.episode_length_buf += 1
    asset.data.root_pos_w[:, 2] = 0.45
    spring_jump.spring_jump_update(env, "base_velocity", sensor_cfg, asset_cfg)

    torch.testing.assert_close(env._sj_max_height, torch.tensor([0.45]))


def test_airborne_before_jump_flag_cannot_be_reused_as_takeoff(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, asset, sensor_cfg, asset_cfg = _make_env(jump_flag=0.0, contact=False, z=0.50)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)
    spring_jump.spring_jump_update(env, "base_velocity", sensor_cfg, asset_cfg)

    env.episode_length_buf += 1
    env.command_manager.command[:, 0] = 1.0
    asset.data.root_pos_w[:, 2] = 0.45
    spring_jump.spring_jump_update(env, "base_velocity", sensor_cfg, asset_cfg)

    assert not env._sj_takeoff_xy_recorded.item()
    assert not env._sj_was_in_flight.item()

    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history[..., 2] = 10.0
    asset.data.root_pos_w[:, 2] = 0.23
    spring_jump.spring_jump_update(env, "base_velocity", sensor_cfg, asset_cfg)

    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history.zero_()
    asset.data.root_pos_w[:, 2] = 0.30
    spring_jump.spring_jump_update(env, "base_velocity", sensor_cfg, asset_cfg)

    assert env._sj_takeoff_xy_recorded.item()
    assert env._sj_was_in_flight.item()


def test_land_pos_is_takeoff_relative_and_continuous_after_landing(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, asset, sensor_cfg, asset_cfg = _make_env(jump_flag=1.0, contact=True, z=0.23)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)
    asset.data.root_pos_w[:, :2] = torch.tensor([[0.4, 0.0]])
    before_takeoff = spring_jump.land_pos(env, "base_velocity", sensor_cfg, target_xy=(1.0, 0.0), asset_cfg=asset_cfg)

    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history.zero_()
    asset.data.root_pos_w[:] = torch.tensor([[0.8, 0.0, 0.50]])
    in_flight = spring_jump.land_pos(env, "base_velocity", sensor_cfg, target_xy=(1.0, 0.0), asset_cfg=asset_cfg)

    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history[..., 2] = 10.0
    asset.data.root_pos_w[:] = torch.tensor([[1.4, 0.0, 0.33]])
    landed = spring_jump.land_pos(env, "base_velocity", sensor_cfg, target_xy=(1.0, 0.0), asset_cfg=asset_cfg)

    env.episode_length_buf += 1
    asset.data.root_pos_w[:, :2] = torch.tensor([[1.8, 0.0]])
    after_landing = spring_jump.land_pos(
        env, "base_velocity", sensor_cfg, target_xy=(1.0, 0.0), asset_cfg=asset_cfg
    )

    torch.testing.assert_close(before_takeoff, torch.zeros(1))
    torch.testing.assert_close(in_flight, torch.zeros(1))
    torch.testing.assert_close(landed, torch.ones(1))
    torch.testing.assert_close(after_landing, torch.ones(1))


def test_flight_reward_persists_after_landing(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, _asset, sensor_cfg, asset_cfg = _make_env(jump_flag=1.0, contact=True, z=0.23)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)

    spring_jump.flight(env, "base_velocity", sensor_cfg, asset_cfg)
    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history.zero_()
    in_flight = spring_jump.flight(env, "base_velocity", sensor_cfg, asset_cfg)
    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history[..., 2] = 10.0
    landed = spring_jump.flight(env, "base_velocity", sensor_cfg, asset_cfg)
    env.episode_length_buf += 1
    after_landing = spring_jump.flight(env, "base_velocity", sensor_cfg, asset_cfg)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)
    after_reset = spring_jump.flight(env, "base_velocity", sensor_cfg, asset_cfg)

    torch.testing.assert_close(in_flight, torch.ones(1))
    torch.testing.assert_close(landed, torch.ones(1))
    torch.testing.assert_close(after_landing, torch.ones(1))
    torch.testing.assert_close(after_reset, torch.zeros(1))


def test_line_z_requires_actual_flight(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, _asset, sensor_cfg, asset_cfg = _make_env(jump_flag=1.0, contact=True, z=0.30, vz=1.25)

    while_grounded = spring_jump.line_z(env, "base_velocity", sensor_cfg, asset_cfg)
    torch.testing.assert_close(while_grounded, torch.zeros(1))

    env.episode_length_buf += 1
    env.scene.sensors["contact_forces"].data.net_forces_w_history.zero_()
    in_flight = spring_jump.line_z(env, "base_velocity", sensor_cfg, asset_cfg)

    torch.testing.assert_close(in_flight, torch.tensor([1.25]))


def test_setting_position_penalty_is_active_only_before_jump(monkeypatch):
    spring_jump = _load_spring_jump(monkeypatch)
    env, asset, sensor_cfg, asset_cfg = _make_env(jump_flag=0.0, contact=True)
    spring_jump.spring_jump_state_reset(env, [0], asset_cfg)
    asset.data.root_pos_w[:, :2] = torch.tensor([[0.10, -0.20]])

    before = spring_jump.position_xy_setting(env, "base_velocity", sensor_cfg, asset_cfg)
    env.episode_length_buf += 1
    env.command_manager.command[:, 0] = 1.0
    after = spring_jump.position_xy_setting(env, "base_velocity", sensor_cfg, asset_cfg)

    torch.testing.assert_close(before, torch.tensor([0.05]))
    torch.testing.assert_close(after, torch.zeros(1))
