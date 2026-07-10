# UIKA Takeoff Reward And State Fix

- Date: 2026-07-11
- Branch: `takeoff`
- Task: Remove pre-takeoff motion incentives and fix reset/push state bugs without changing the crouch/stand height targets.

## Confirmed Heights

- Pre-jump crouch base height: about `0.23 m` (`setting_target=0.24`).
- Standing/post-landing base height: about `0.33 m` (`stance_target=0.3357`).
- These values remain unchanged.

## Behavioral Contract

1. Every reset writes the Takeoff-specific lower crouch joint positions and zero joint velocities to simulation.
2. Reward and observation evaluation may update jump bookkeeping but must never apply an external push.
3. The upward training push is owned by one interval event; training samples it once per episode and Play always disables it.
4. Height reached before the jump flag is ignored. Maximum jump height is restarted when the flag rises and tracked only until landing.
5. The actual takeoff position is the final contact position before the first all-feet-air frame.
6. Pre-trigger XY position drift and XY velocity are penalized.
7. `line_z` and `flight` are active only after real takeoff and before landing.
8. Landing accuracy is measured from the actual takeoff position to the requested offset and is paid at most once. The event reward is divided by `env.step_dt` because RewardManager applies `dt` afterwards.
9. First contact does not terminate the episode. Existing post-landing height, orientation, joint and planar-velocity terms continue training stable recovery.

## Implementation

- Give Takeoff a task-specific default state at `0.23 m` using the existing lower crouch joint target, then add an exact-default joint reset event using `mdp.reset_joints_by_offset` with zero offsets.
- Make `spring_jump_update()` state-only.
- Add a dedicated interval push event and keep the training probability/velocity values in its config.
- Add rising-edge, takeoff, landing and one-shot landing-reward buffers to spring-jump state.
- Add a pre-trigger XY position-drift reward helper and enable it together with the existing X/Y velocity helpers.
- Change flight, vertical velocity and landing rewards to the phase contract above.

## Compatibility

- Actor/critic observation shapes and action shape remain unchanged, so old checkpoints still load.
- Reward distribution, reset state and push timing change materially. Training should start as a new run rather than resume an old critic.
- The shared UIKA asset's current user-modified default joint angles and replacement URDF/meshes are preserved.

## Verification

- CPU fake-environment behavior tests cover side-effect-free rewards, phase gates, max-height reset, takeoff-relative landing and one-shot landing reward.
- Configuration tests cover exact default-joint reset and active pre-trigger drift/velocity penalties.
- A GPU zero-action Play smoke verifies the robot starts at the configured crouch joints and receives no upward push after the flag.
- A short training smoke verifies manager setup and one learning iteration.
