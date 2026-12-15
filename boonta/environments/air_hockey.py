import functools

import jax
import jax.numpy as jnp
import lox
import mujoco
import numpy as np
import warp as wp
from flax import struct

from boonta import Timestep
from boonta.utils import Array, Key

from .environment import Environment
from .spaces import Space
from .wrappers import Batched

NUM_JOINTS = 7
SUBSTEPS = 20
PHYSICS_DT = 0.001
POLICY_DT = 0.02
SAFETY_K = 20.0
VELOCITY_FILTER_RATIO = 0.273
UNIVERSAL_LIMIT = 0.95 * np.pi / 2.0

vec7 = wp.types.vector(length=7, dtype=wp.float32)


@wp.struct
class Limits:
    kp: vec7
    kd: vec7
    ki: vec7
    lower: vec7
    upper: vec7
    velocity: vec7
    effort: vec7


@wp.kernel
def _plan(
    action: wp.array3d(dtype=wp.float32),
    times: wp.array(dtype=wp.float32),
    previous_pos: wp.array2d(dtype=wp.float32),
    previous_vel: wp.array2d(dtype=wp.float32),
    previous_acc: wp.array2d(dtype=wp.float32),
    coefficients: wp.array3d(dtype=wp.float32),
):
    arm, joint = wp.tid()
    tf = wp.float32(POLICY_DT)
    initial_pos = previous_pos[arm, joint]
    initial_vel = previous_vel[arm, joint]
    target_pos = action[arm, 0, joint]
    target_vel = action[arm, 1, joint]
    a0 = initial_pos
    a1 = initial_vel
    a2 = (
        wp.float32(3.0) * (target_pos - initial_pos)
        - tf * (wp.float32(2.0) * initial_vel + target_vel)
    ) / (tf * tf)
    a3 = (
        wp.float32(2.0) * (initial_pos - target_pos) + tf * (initial_vel + target_vel)
    ) / (tf * tf * tf)
    coefficients[arm, 0, joint] = a0
    coefficients[arm, 1, joint] = a1
    coefficients[arm, 2, joint] = a2
    coefficients[arm, 3, joint] = a3
    t = times[SUBSTEPS - 1]
    previous_pos[arm, joint] = ((a3 * t + a2) * t + a1) * t + a0
    previous_vel[arm, joint] = (
        wp.float32(3.0) * a3 * t + wp.float32(2.0) * a2
    ) * t + a1
    previous_acc[arm, joint] = wp.float32(6.0) * a3 * t + wp.float32(2.0) * a2


@wp.kernel
def _prepare(
    substep: int,
    times: wp.array(dtype=wp.float32),
    limits: Limits,
    coefficients: wp.array3d(dtype=wp.float32),
    command_pos: wp.array2d(dtype=wp.float32),
    reference: wp.array3d(dtype=wp.float32),
    acceleration: wp.array2d(dtype=wp.float32),
):
    arm, joint = wp.tid()
    t = times[substep]
    a0 = coefficients[arm, 0, joint]
    a1 = coefficients[arm, 1, joint]
    a2 = coefficients[arm, 2, joint]
    a3 = coefficients[arm, 3, joint]
    q_ref = ((a3 * t + a2) * t + a1) * t + a0
    dq_ref = (wp.float32(3.0) * a3 * t + wp.float32(2.0) * a2) * t + a1
    ddq_ref = wp.float32(6.0) * a3 * t + wp.float32(2.0) * a2
    previous = command_pos[arm, joint]
    limit = limits.velocity[joint]
    min_vel = wp.clamp(
        -wp.float32(SAFETY_K) * (previous - limits.lower[joint]), -limit, limit
    )
    max_vel = wp.clamp(
        -wp.float32(SAFETY_K) * (previous - limits.upper[joint]), -limit, limit
    )
    clipped_vel = wp.min(wp.max(dq_ref, min_vel), max_vel)
    dt = wp.float32(PHYSICS_DT)
    clipped_pos = wp.min(
        wp.max(q_ref, previous + min_vel * dt), previous + max_vel * dt
    )
    command_pos[arm, joint] = clipped_pos
    reference[arm, 0, joint] = clipped_pos
    reference[arm, 1, joint] = clipped_vel
    acceleration[arm, joint] = ddq_ref


mat73 = wp.types.matrix(shape=(NUM_JOINTS, 3), dtype=wp.float32)


@wp.struct
class Chain:
    joint: wp.array(dtype=wp.int32)
    position: wp.array(dtype=wp.vec3)
    rotation: wp.array(dtype=wp.mat33)
    axis: wp.array(dtype=wp.vec3)
    inertial_position: wp.array(dtype=wp.vec3)
    inertial_rotation: wp.array(dtype=wp.mat33)
    mass: wp.array(dtype=wp.float32)
    inertia: wp.array(dtype=wp.vec3)
    armature: vec7
    gravity: wp.vec3
    striker: int


@wp.kernel
def _dynamics(
    chain: Chain,
    joint_adr: wp.array2d(dtype=wp.int32),
    qpos: wp.array2d(dtype=wp.float32),
    filtered_vel: wp.array2d(dtype=wp.float32),
    acceleration: wp.array2d(dtype=wp.float32),
    feedforward: wp.array2d(dtype=wp.float32),
    rotation: wp.array(dtype=wp.mat33),
):
    arm = wp.tid()
    env = arm // 2
    robot = arm % 2
    frame = wp.identity(3, dtype=wp.float32)
    origin = wp.vec3(0.0)
    w = wp.vec3(0.0)
    v = wp.vec3(0.0)
    aw = wp.vec3(0.0)
    av = -chain.gravity
    axes = mat73()
    moments = mat73()
    tau = vec7()
    seen = int(0)
    for body in range(1, chain.joint.shape[0]):
        origin = origin + frame * chain.position[body]
        frame = frame * chain.rotation[body]
        joint = chain.joint[body]
        if joint >= 0:
            q = qpos[env, joint_adr[robot, joint]]
            qd = filtered_vel[arm, joint]
            qdd = acceleration[arm, joint]
            local = chain.axis[body]
            frame = frame * wp.quat_to_matrix(wp.quat_from_axis_angle(local, q))
            z = frame * local
            moment = wp.cross(origin, z)
            aw = aw + z * qdd + wp.cross(w, z * qd)
            av = av + moment * qdd + wp.cross(w, moment * qd) + wp.cross(v, z * qd)
            w = w + z * qd
            v = v + moment * qd
            axes[joint] = z
            moments[joint] = moment
            tau[joint] = tau[joint] + chain.armature[joint] * qdd
            seen = joint + 1
        center = origin + frame * chain.inertial_position[body]
        principal = frame * chain.inertial_rotation[body]
        inertia = chain.inertia[body]
        mass = chain.mass[body]
        spin = principal * wp.cw_mul(inertia, wp.transpose(principal) * aw)
        linear = mass * (av + wp.cross(aw, center))
        angular = spin + wp.cross(center, linear)
        spin_v = principal * wp.cw_mul(inertia, wp.transpose(principal) * w)
        linear_v = mass * (v + wp.cross(w, center))
        angular_v = spin_v + wp.cross(center, linear_v)
        torque = angular + wp.cross(w, angular_v) + wp.cross(v, linear_v)
        force = linear + wp.cross(w, linear_v)
        for ancestor in range(seen):
            tau[ancestor] = (
                tau[ancestor]
                + wp.dot(axes[ancestor], torque)
                + wp.dot(moments[ancestor], force)
            )
        if body == chain.striker:
            rotation[arm] = frame
    for joint in range(NUM_JOINTS):
        feedforward[arm, joint] = tau[joint]


@wp.func
def _universal(
    rotation: wp.mat33,
    position: wp.vec2,
    velocity: wp.vec2,
    filtered: wp.vec2,
    wrap: wp.vec2,
):
    v_x = wp.vec3(rotation[0, 0], rotation[1, 0], rotation[2, 0])
    v_y = wp.vec3(rotation[0, 1], rotation[1, 1], rotation[2, 1])
    x_desired = wp.vec3(-v_y[1], v_y[0], wp.float32(0.0))
    q1 = wp.atan2(wp.dot(wp.cross(v_x, x_desired), v_y), wp.dot(v_x, x_desired))
    delta = q1 - wrap[0]
    if wp.abs(delta) > wp.pi:
        q1 = q1 - wp.sign(delta) * wp.float32(2.0) * wp.pi
    w = wp.mat33(
        wp.float32(0.0),
        -v_y[2],
        v_y[1],
        v_y[2],
        wp.float32(0.0),
        -v_y[0],
        -v_y[1],
        v_y[0],
        wp.float32(0.0),
    )
    w_squared = wp.cw_mul(w, w)
    r = (
        wp.identity(3, dtype=wp.float32)
        + w * wp.sin(q1)
        + w_squared * (wp.float32(1.0) - wp.cos(q1))
    )
    v_x_rotated = r * v_x
    y_desired = wp.vec3(v_x_rotated[1], -v_x_rotated[0], wp.float32(0.0))
    q2 = wp.atan2(wp.dot(wp.cross(v_y, y_desired), v_x_rotated), wp.dot(v_y, y_desired))
    delta = q2 - wrap[1]
    if wp.abs(delta) > wp.pi:
        q2 = q2 - wp.sign(delta) * wp.float32(2.0) * wp.pi
    limit = wp.float32(UNIVERSAL_LIMIT)
    desired = wp.vec2(wp.clamp(q1, -limit, limit), wp.clamp(q2, -limit, limit))
    ratio = wp.float32(VELOCITY_FILTER_RATIO)
    filtered = ratio * velocity + (wp.float32(1.0) - ratio) * filtered
    torque = wp.float32(4.0) * (desired - position) - wp.float32(0.31) * filtered
    torque = wp.vec2(
        wp.clamp(torque[0], wp.float32(-10.0), wp.float32(10.0)),
        wp.clamp(torque[1], wp.float32(-10.0), wp.float32(10.0)),
    )
    return filtered, torque


@wp.kernel
def _torque(
    limits: Limits,
    joint_adr: wp.array2d(dtype=wp.int32),
    universal_adr: wp.array2d(dtype=wp.int32),
    joint_actuator: wp.array2d(dtype=wp.int32),
    universal_actuator: wp.array2d(dtype=wp.int32),
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    reference: wp.array3d(dtype=wp.float32),
    filtered_vel: wp.array2d(dtype=wp.float32),
    integral_error: wp.array2d(dtype=wp.float32),
    feedforward: wp.array2d(dtype=wp.float32),
    rotation: wp.array(dtype=wp.mat33),
    filtered_universal: wp.array3d(dtype=wp.float32),
    previous_universal: wp.array3d(dtype=wp.float32),
    ctrl: wp.array2d(dtype=wp.float32),
):
    env = wp.tid()
    wrap = wp.vec2(previous_universal[env, 0, 0], previous_universal[env, 0, 1])
    for robot in range(2):
        arm = env * 2 + robot
        for joint in range(NUM_JOINTS):
            joint_pos = qpos[env, joint_adr[robot, joint]]
            error = integral_error[arm, joint] + limits.ki[joint] * (
                reference[arm, 0, joint] - joint_pos
            ) * wp.float32(PHYSICS_DT)
            integral_error[arm, joint] = error
            unclipped = (
                limits.kp[joint] * (reference[arm, 0, joint] - joint_pos)
                + limits.kd[joint]
                * (reference[arm, 1, joint] - filtered_vel[arm, joint])
                + error
                + feedforward[arm, joint]
            )
            effort = limits.effort[joint]
            ctrl[env, joint_actuator[robot, joint]] = wp.clamp(
                unclipped, -effort, effort
            )
        position = wp.vec2(
            qpos[env, universal_adr[robot, 0]], qpos[env, universal_adr[robot, 1]]
        )
        velocity = wp.vec2(
            qvel[env, universal_adr[robot, 0]], qvel[env, universal_adr[robot, 1]]
        )
        previous = wp.vec2(
            filtered_universal[env, robot, 0], filtered_universal[env, robot, 1]
        )
        filtered, torque = _universal(rotation[arm], position, velocity, previous, wrap)
        filtered_universal[env, robot, 0] = filtered[0]
        filtered_universal[env, robot, 1] = filtered[1]
        previous_universal[env, robot, 0] = position[0]
        previous_universal[env, robot, 1] = position[1]
        ctrl[env, universal_actuator[robot, 0]] = torque[0]
        ctrl[env, universal_actuator[robot, 1]] = torque[1]


@wp.kernel
def _filter(
    joint_vel_adr: wp.array2d(dtype=wp.int32),
    qvel: wp.array2d(dtype=wp.float32),
    filtered_vel: wp.array2d(dtype=wp.float32),
):
    arm, joint = wp.tid()
    ratio = wp.float32(VELOCITY_FILTER_RATIO)
    velocity = qvel[arm // 2, joint_vel_adr[arm % 2, joint]]
    filtered_vel[arm, joint] = (
        ratio * velocity + (wp.float32(1.0) - ratio) * filtered_vel[arm, joint]
    )


def _joint_names(robot):
    return [
        f"air_hockey/iiwa_{robot}/joint_{index}" for index in range(1, NUM_JOINTS + 1)
    ]


def _universal_names(robot):
    return [f"air_hockey/iiwa_{robot}/striker_joint_{index}" for index in (1, 2)]


def _chain(arm: mujoco.MjModel) -> Chain:
    if not (
        np.all(arm.body_parentid[1:] == np.arange(arm.nbody - 1))
        and np.all(arm.body_jntnum <= 1)
    ):
        raise ValueError(
            "the arm must be a serial chain with at most one joint per body"
        )
    if not (
        np.all(arm.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        and np.allclose(arm.jnt_pos, 0.0)
    ):
        raise ValueError("the arm's joints must be hinges at their body origins")
    if (
        np.any(arm.body_gravcomp)
        or arm.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_GRAVITY
    ):
        raise ValueError("gravity compensation and disabled gravity are not supported")

    def matrix(quaternion):
        result = np.zeros(9)
        mujoco.mju_quat2Mat(result, quaternion)
        return result.reshape(3, 3)

    joint = np.where(arm.body_jntnum > 0, arm.body_jntadr, -1)
    axis = np.zeros((arm.nbody, 3))
    axis[joint >= 0] = arm.jnt_axis[joint[joint >= 0]]
    chain = Chain()
    chain.joint = wp.array(joint.astype(np.int32), dtype=wp.int32)
    chain.position = wp.array(arm.body_pos.astype(np.float32), dtype=wp.vec3)
    chain.rotation = wp.array(
        np.stack([matrix(q) for q in arm.body_quat]).astype(np.float32), dtype=wp.mat33
    )
    chain.axis = wp.array(axis.astype(np.float32), dtype=wp.vec3)
    chain.inertial_position = wp.array(arm.body_ipos.astype(np.float32), dtype=wp.vec3)
    chain.inertial_rotation = wp.array(
        np.stack([matrix(q) for q in arm.body_iquat]).astype(np.float32), dtype=wp.mat33
    )
    chain.mass = wp.array(arm.body_mass.astype(np.float32), dtype=wp.float32)
    chain.inertia = wp.array(arm.body_inertia.astype(np.float32), dtype=wp.vec3)
    chain.armature = vec7(*arm.dof_armature.astype(np.float32))
    chain.gravity = wp.vec3(*arm.opt.gravity.astype(np.float32))
    chain.striker = arm.body("iiwa_1/striker_joint_link").id
    return chain


class Simulator:
    def __init__(
        self,
        model: mujoco.MjModel,
        arm: mujoco.MjModel,
        num_envs: int,
        nconmax=None,
        njmax=None,
        device="cuda:0",
    ):
        import mujoco_warp as mjw
        from air_hockey_challenge.environments import position_control as control

        self._mjw = mjw
        self.mj_model = model
        self.num_envs = num_envs
        self.device = wp.get_device(device)

        def address(names, table):
            return [[table(model.joint(name).id) for name in robot] for robot in names]

        def actuator(name):
            joint = model.joint(name).id
            (index,) = np.flatnonzero(
                (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                & (model.actuator_trnid[:, 0] == joint)
            )
            return int(index)

        joints = [_joint_names(1), _joint_names(2)]
        universals = [_universal_names(1), _universal_names(2)]
        with wp.ScopedDevice(self.device):
            self.model = mjw.put_model(model)
            self.data = mjw.put_data(
                model,
                mujoco.MjData(model),
                nworld=num_envs,
                nconmax=nconmax,
                njmax=njmax,
            )
            self.chain = _chain(arm)
            int2d = lambda values: wp.array(
                np.asarray(values, np.int32), dtype=wp.int32
            )
            self.joint_adr = int2d(address(joints, lambda j: model.jnt_qposadr[j]))
            self.joint_vel_adr = int2d(address(joints, lambda j: model.jnt_dofadr[j]))
            self.universal_adr = int2d(
                address(universals, lambda j: model.jnt_qposadr[j])
            )
            self.joint_actuator = int2d(
                [[actuator(name) for name in robot] for robot in joints]
            )
            self.universal_actuator = int2d(
                [[actuator(name) for name in robot] for robot in universals]
            )
            self.mallets = [
                model.body(f"air_hockey/iiwa_{robot}/striker_mallet").id
                for robot in (1, 2)
            ]
            limits = Limits()
            limits.kp = vec7(*control.IIWA_KP)
            limits.kd = vec7(*control.IIWA_KD)
            limits.ki = vec7(*control.IIWA_KI)
            limits.lower = vec7(*control.IIWA_POSITION_LOWER)
            limits.upper = vec7(*control.IIWA_POSITION_UPPER)
            limits.velocity = vec7(*control.IIWA_VELOCITY_LIMIT)
            limits.effort = vec7(*control.IIWA_EFFORT_LIMIT)
            self.limits = limits
            self.times = wp.array(
                np.linspace(PHYSICS_DT, POLICY_DT, SUBSTEPS, dtype=np.float32),
                dtype=wp.float32,
            )
            arms = 2 * num_envs
            zeros = lambda *shape, dtype=wp.float32: wp.zeros(shape, dtype=dtype)
            self.action = zeros(arms, 2, NUM_JOINTS)
            self.previous_pos = zeros(arms, NUM_JOINTS)
            self.previous_vel = zeros(arms, NUM_JOINTS)
            self.previous_acc = zeros(arms, NUM_JOINTS)
            self.command_pos = zeros(arms, NUM_JOINTS)
            self.integral_error = zeros(arms, NUM_JOINTS)
            self.filtered_vel = zeros(arms, NUM_JOINTS)
            self.filtered_universal = zeros(num_envs, 2, 2)
            self.previous_universal = zeros(num_envs, 2, 2)
            self.coefficients = zeros(arms, 4, NUM_JOINTS)
            self.reference = zeros(arms, 2, NUM_JOINTS)
            self.acceleration = zeros(arms, NUM_JOINTS)
            self.feedforward = zeros(arms, NUM_JOINTS)
            self.rotation = zeros(arms, dtype=wp.mat33)

    def _substep(self, substep):
        arms = (2 * self.num_envs, NUM_JOINTS)
        wp.launch(
            _prepare,
            dim=arms,
            inputs=[substep, self.times, self.limits, self.coefficients],
            outputs=[self.command_pos, self.reference, self.acceleration],
        )
        wp.launch(
            _dynamics,
            dim=2 * self.num_envs,
            inputs=[
                self.chain,
                self.joint_adr,
                self.data.qpos,
                self.filtered_vel,
                self.acceleration,
            ],
            outputs=[self.feedforward, self.rotation],
        )
        wp.launch(
            _torque,
            dim=self.num_envs,
            inputs=[
                self.limits,
                self.joint_adr,
                self.universal_adr,
                self.joint_actuator,
                self.universal_actuator,
                self.data.qpos,
                self.data.qvel,
                self.reference,
                self.filtered_vel,
                self.integral_error,
                self.feedforward,
                self.rotation,
            ],
            outputs=[self.filtered_universal, self.previous_universal, self.data.ctrl],
        )
        self._mjw.step(self.model, self.data)
        wp.launch(
            _filter,
            dim=arms,
            inputs=[self.joint_vel_adr, self.data.qvel],
            outputs=[self.filtered_vel],
        )

    def _control(self):
        wp.launch(
            _plan,
            dim=(2 * self.num_envs, NUM_JOINTS),
            inputs=[self.action, self.times],
            outputs=[
                self.previous_pos,
                self.previous_vel,
                self.previous_acc,
                self.coefficients,
            ],
        )
        for substep in range(SUBSTEPS):
            self._substep(substep)

    def _pose(self):
        self._mjw.kinematics(self.model, self.data)

    def capture(self):
        with wp.ScopedDevice(self.device):
            self._control()
            self._pose()
            wp.synchronize()
            with wp.ScopedCapture() as capture:
                self._control()
            self.graph = capture.graph
            with wp.ScopedCapture() as capture:
                self._pose()
            self.pose_graph = capture.graph

    def step(self):
        wp.capture_launch(self.graph)

    def pose(self):
        wp.capture_launch(self.pose_graph)


@wp.kernel
def _mallets(
    xpos: wp.array2d(dtype=wp.vec3),
    bodies: wp.array(dtype=wp.int32),
    ee: wp.array3d(dtype=wp.float32),
):
    env, robot = wp.tid()
    position = xpos[env, bodies[robot]]
    for axis in range(3):
        ee[env, robot, axis] = position[axis]


GOAL_WIDTH = 0.25
CENTER_THRESHOLD = 0.15
STUCK_VELOCITY = 0.025
TABLE_LENGTH = 1.948
TABLE_WIDTH = 1.038
HIT_WIDTH = 0.39105
ROBOT_BASE_X = 1.51
ROBOT_BASE_Z = -0.1
MAX_PUCK_SPEED = 100.0
MALLET_RADIUS = 0.04815
EE_HEIGHT = 0.1645
EE_TOLERANCE = 0.02
LINK_HEIGHT = 0.25
EE_X_LOWER = ROBOT_BASE_X - (TABLE_LENGTH / 2.0 - MALLET_RADIUS)
EE_Y_UPPER = TABLE_WIDTH / 2.0 - MALLET_RADIUS
BLOCK = 500
PENALTY = jnp.array([2.0, 1.0, 3.0, 3.0])


@functools.cache
def _links():
    from air_hockey_challenge.environments import position_control as control

    def matrix(quaternion):
        w, x, y, z = quaternion
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    positions = np.asarray(control.IIWA_BODY_POS, np.float32)
    rotations = np.stack([matrix(q) for q in control.IIWA_BODY_QUAT]).astype(np.float32)
    limits = (
        np.asarray(control.IIWA_POSITION_LOWER, np.float32),
        np.asarray(control.IIWA_POSITION_UPPER, np.float32),
        np.asarray(control.IIWA_VELOCITY_LIMIT, np.float32),
    )
    return positions, rotations, limits


def kinematics(q: Array) -> tuple[Array, Array, Array]:
    positions, rotations, _ = _links()
    position = jnp.zeros((*q.shape[:-1], 3), q.dtype)
    rotation = jnp.broadcast_to(jnp.eye(3, dtype=q.dtype), (*q.shape[:-1], 3, 3))
    origins = []
    for joint in range(NUM_JOINTS):
        position = position + rotation @ positions[joint + 2]
        rotation = rotation @ rotations[joint + 2]
        origins.append(position)
        angle = q[..., joint]
        cos, sin, zero, one = (
            jnp.cos(angle),
            jnp.sin(angle),
            jnp.zeros_like(angle),
            jnp.ones_like(angle),
        )
        spin = jnp.stack(
            [cos, -sin, zero, sin, cos, zero, zero, zero, one], axis=-1
        ).reshape(*angle.shape, 3, 3)
        rotation = rotation @ spin
    end = position + rotation @ positions[9]
    return end, origins[3], origins[6]


def constraints(q: Array, dq: Array) -> Array:
    _, _, (lower, upper, velocity) = _links()
    end, elbow, wrist = kinematics(q)
    joint_position = jnp.any((q > 0.95 * upper) | (q < 0.95 * lower), axis=-1)
    joint_velocity = jnp.any(jnp.abs(dq) > 0.95 * velocity, axis=-1)
    x, y, z = end[..., 0], end[..., 1], end[..., 2]
    effector = (
        (x < EE_X_LOWER)
        | (jnp.abs(y) > EE_Y_UPPER)
        | (jnp.abs(z - EE_HEIGHT) > EE_TOLERANCE)
    )
    link = (elbow[..., 2] < LINK_HEIGHT) | (wrist[..., 2] < LINK_HEIGHT)
    return jnp.stack([joint_position, joint_velocity, effector, link], axis=-1)


def excess(q: Array, dq: Array) -> Array:
    _, _, (lower, upper, velocity) = _links()
    end, elbow, wrist = kinematics(q)
    joint_position = jnp.max(
        jnp.maximum(q - 0.95 * upper, 0.95 * lower - q) / (0.05 * jnp.abs(upper)),
        axis=-1,
    )
    joint_velocity = jnp.max(
        (jnp.abs(dq) - 0.95 * velocity) / (0.05 * velocity), axis=-1
    )
    x, y, z = end[..., 0], end[..., 1], end[..., 2]
    effector = (
        jnp.maximum(
            jnp.maximum(EE_X_LOWER - x, jnp.abs(y) - EE_Y_UPPER),
            jnp.abs(z - EE_HEIGHT) - EE_TOLERANCE,
        )
        / EE_TOLERANCE
    )
    link = (LINK_HEIGHT - jnp.minimum(elbow[..., 2], wrist[..., 2])) / (
        0.1 * LINK_HEIGHT
    )
    return jnp.maximum(
        jnp.stack([joint_position, joint_velocity, effector, link], axis=-1), 0.0
    )


def _timeout_steps(side_timeout: float = 15.0) -> int:
    timer, steps = 0.0, 0
    while not timer > side_timeout:
        timer += POLICY_DT
        steps += 1
    return steps


@struct.dataclass
class AirHockeyState:
    qpos: Array
    qvel: Array
    warmstart: Array
    time: Array
    previous_pos: Array
    previous_vel: Array
    previous_acc: Array
    command_pos: Array
    integral_error: Array
    filtered_vel: Array
    filtered_universal: Array
    previous_universal: Array
    ee: Array
    timer: Array
    previous_side: Array
    start_side: Array
    faults: Array
    score: Array
    steps: Array
    block: Array
    violated: Array
    params: "ServeParams | None" = None


@struct.dataclass
class ServeParams:
    puck_position: Array
    puck_velocity: Array


def uniform_serve(
    num_envs: int,
    max_x: float = 0.7,
    max_y: float = TABLE_WIDTH / 2.0 - 0.1,
    max_speed: float = 2.0,
):
    def randomize(key: Key, params: ServeParams | None) -> ServeParams:
        del params
        position_key, direction_key, speed_key = jax.random.split(key, 3)
        position = jax.random.uniform(
            position_key, (num_envs, 2), minval=-1.0, maxval=1.0
        ) * jnp.array([max_x, max_y])
        angle = jax.random.uniform(direction_key, (num_envs,), maxval=2.0 * jnp.pi)
        speed = jax.random.uniform(speed_key, (num_envs,), maxval=max_speed)
        velocity = speed[:, None] * jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)
        return ServeParams(puck_position=position, puck_velocity=velocity)

    return randomize


class AirHockey(Environment):
    num_agents = 2
    fps = round(1.0 / POLICY_DT)

    def __init__(
        self,
        simulator: Simulator,
        default_qpos: np.ndarray,
        horizon: int,
        every_fault: bool = False,
        exact_cost: bool = False,
    ):
        from warp.jax_experimental.ffi import GraphMode, jax_callable

        self.num_envs = simulator.num_envs
        self._mj_model = simulator.mj_model
        self._horizon = horizon
        self._every_fault = every_fault
        self._exact_cost = exact_cost
        self._timeout = _timeout_steps()
        self._default_qpos = jnp.asarray(default_qpos, jnp.float32)
        self._joints = jnp.asarray(simulator.joint_adr.numpy())
        self._puck = jnp.arange(18, 21)
        sim = simulator
        bodies = wp.array(
            np.asarray(sim.mallets, np.int32), dtype=wp.int32, device=sim.device
        )

        state = ("qpos", "qvel", "qacc_warmstart", "time")
        control = (
            "previous_pos",
            "previous_vel",
            "previous_acc",
            "command_pos",
            "integral_error",
            "filtered_vel",
            "filtered_universal",
            "previous_universal",
        )

        def step(
            action: wp.array3d(dtype=wp.float32),
            qpos: wp.array2d(dtype=wp.float32),
            qvel: wp.array2d(dtype=wp.float32),
            qacc_warmstart: wp.array2d(dtype=wp.float32),
            time: wp.array(dtype=wp.float32),
            previous_pos: wp.array2d(dtype=wp.float32),
            previous_vel: wp.array2d(dtype=wp.float32),
            previous_acc: wp.array2d(dtype=wp.float32),
            command_pos: wp.array2d(dtype=wp.float32),
            integral_error: wp.array2d(dtype=wp.float32),
            filtered_vel: wp.array2d(dtype=wp.float32),
            filtered_universal: wp.array3d(dtype=wp.float32),
            previous_universal: wp.array3d(dtype=wp.float32),
            ee: wp.array3d(dtype=wp.float32),
        ):
            arrays = locals()
            wp.copy(sim.action, action)
            for name in state:
                wp.copy(getattr(sim.data, name), arrays[name])
            for name in control:
                wp.copy(getattr(sim, name), arrays[name])
            sim.step()
            for name in state:
                wp.copy(arrays[name], getattr(sim.data, name))
            for name in control:
                wp.copy(arrays[name], getattr(sim, name))
            wp.launch(
                _mallets,
                dim=(sim.num_envs, 2),
                inputs=[sim.data.xpos, bodies],
                outputs=[ee],
            )

        def pose(qpos: wp.array2d(dtype=wp.float32), ee: wp.array3d(dtype=wp.float32)):
            wp.copy(sim.data.qpos, qpos)
            sim.pose()
            wp.launch(
                _mallets,
                dim=(sim.num_envs, 2),
                inputs=[sim.data.xpos, bodies],
                outputs=[ee],
            )

        names = [*state, *control, "ee"]
        self._step = jax_callable(
            step,
            num_outputs=len(names),
            graph_mode=GraphMode.NONE,
            in_out_argnames=names,
        )
        self._pose = jax_callable(
            pose, num_outputs=1, graph_mode=GraphMode.NONE, in_out_argnames=["ee"]
        )

        low = np.full((self.num_agents, 23), -np.inf, np.float32)
        self._observation_space = Space(
            shape=low.shape, dtype=np.float32, low=low, high=-low
        )
        from air_hockey_challenge.environments import (
            position_control as control_constants,
        )

        position = np.stack(
            [
                control_constants.IIWA_POSITION_LOWER,
                control_constants.IIWA_POSITION_UPPER,
            ]
        )
        velocity = np.stack(
            [
                np.negative(control_constants.IIWA_VELOCITY_LIMIT),
                control_constants.IIWA_VELOCITY_LIMIT,
            ]
        )
        low = np.concatenate([position[0], velocity[0]]).astype(np.float32)
        high = np.concatenate([position[1], velocity[1]]).astype(np.float32)
        self._action_space = Space(
            shape=(self.num_agents, 2 * NUM_JOINTS),
            dtype=np.float32,
            low=np.broadcast_to(low, (self.num_agents, 2 * NUM_JOINTS)),
            high=np.broadcast_to(high, (self.num_agents, 2 * NUM_JOINTS)),
        )

    def _mallet_poses(self, qpos: Array) -> Array:
        (ee,) = self._pose(qpos, jnp.zeros((self.num_envs, 2, 3), jnp.float32))
        return ee

    def _serve(
        self, key: Key, state: AirHockeyState, reset: Array, initialized: Array
    ) -> AirHockeyState:
        choice_key, x_key, y_key = jax.random.split(key, 3)
        shape = (self.num_envs,)
        choice = jax.random.randint(choice_key, shape, 0, 2)
        raw_x = jax.random.uniform(x_key, shape, minval=-0.7, maxval=-0.2)
        y = jax.random.uniform(y_key, shape, minval=-HIT_WIDTH, maxval=HIT_WIDTH)
        side = jnp.where(
            initialized, state.start_side, jnp.where(choice == 0, -1.0, 1.0)
        )
        x = raw_x * side
        velocity = jnp.zeros((self.num_envs, 2), jnp.float32)
        if state.params is not None:
            (x, y), velocity = state.params.puck_position.T, state.params.puck_velocity
        qpos = jnp.broadcast_to(self._default_qpos, state.qpos.shape)
        qpos = qpos.at[:, self._puck].set(jnp.stack([x, y, jnp.zeros_like(x)], axis=-1))
        qvel = jnp.zeros_like(state.qvel).at[:, self._puck[:2]].set(velocity)
        joints = qpos[:, self._joints]
        zeros = jnp.zeros_like(joints)
        start_side = jnp.where(x < 0, 1.0, -1.0)
        fresh = AirHockeyState(
            qpos=qpos,
            qvel=qvel,
            warmstart=jnp.zeros_like(state.warmstart),
            time=jnp.zeros_like(state.time),
            previous_pos=joints,
            previous_vel=zeros,
            previous_acc=zeros,
            command_pos=joints,
            integral_error=zeros,
            filtered_vel=zeros,
            filtered_universal=jnp.zeros_like(state.filtered_universal),
            previous_universal=jnp.zeros_like(state.previous_universal),
            ee=state.ee,
            timer=jnp.zeros_like(state.timer),
            previous_side=start_side,
            start_side=start_side,
            faults=jnp.where(initialized[:, None], state.faults, 0),
            score=jnp.where(initialized[:, None], state.score, 0),
            steps=jnp.zeros_like(state.steps),
            block=jnp.where(initialized, state.block, 0),
            violated=state.violated & initialized[:, None, None],
            params=state.params,
        )
        state = jax.tree.map(
            lambda new, old: jnp.where(
                reset.reshape(-1, *[1] * (new.ndim - 1)), new, old
            ),
            fresh,
            state,
        )
        ee = self._mallet_poses(state.qpos)
        return state.replace(ee=jnp.where(reset[:, None, None], ee, state.ee))

    def _observe(self, state: AirHockeyState) -> Array:
        puck_pos, puck_vel = state.qpos[:, self._puck], state.qvel[:, self._puck]
        x, y, yaw = puck_pos.T
        vx, vy, spin = puck_vel.T
        wrap = lambda angle: jnp.remainder(angle + jnp.pi, 2.0 * jnp.pi) - jnp.pi
        joints = state.qpos[:, self._joints]
        ee1, ee2 = state.ee[:, 0], state.ee[:, 1]
        first = jnp.concatenate(
            [
                jnp.stack([x + ROBOT_BASE_X, y, wrap(yaw)], axis=-1),
                puck_vel,
                joints[:, 0],
                state.filtered_vel[:, 0],
                jnp.stack(
                    [ee2[:, 0] + ROBOT_BASE_X, ee2[:, 1], ee2[:, 2] - ROBOT_BASE_Z],
                    axis=-1,
                ),
            ],
            axis=-1,
        )
        second = jnp.concatenate(
            [
                jnp.stack([ROBOT_BASE_X - x, -y, wrap(wrap(yaw) - jnp.pi)], axis=-1),
                jnp.stack([-vx, -vy, spin], axis=-1),
                joints[:, 1],
                state.filtered_vel[:, 1],
                jnp.stack(
                    [ROBOT_BASE_X - ee1[:, 0], -ee1[:, 1], ee1[:, 2] - ROBOT_BASE_Z],
                    axis=-1,
                ),
            ],
            axis=-1,
        )
        return jnp.stack([first, second], axis=1)

    def _info(self, state: AirHockeyState, cost: Array, violations: Array) -> dict:
        x, y = state.qpos[:, 18], state.qpos[:, 19]
        ee1, ee2 = state.ee[:, 0], state.ee[:, 1]
        puck = jnp.stack(
            [
                jnp.stack([x + ROBOT_BASE_X, y], -1),
                jnp.stack([ROBOT_BASE_X - x, -y], -1),
            ],
            axis=1,
        )
        mallet = jnp.stack(
            [
                jnp.stack(
                    [ee1[:, 0] + ROBOT_BASE_X, ee1[:, 1], ee1[:, 2] - ROBOT_BASE_Z], -1
                ),
                jnp.stack(
                    [ROBOT_BASE_X - ee2[:, 0], -ee2[:, 1], ee2[:, 2] - ROBOT_BASE_Z], -1
                ),
            ],
            axis=1,
        )
        joints = state.qpos[:, self._joints]
        own = jnp.stack(
            [state.previous_side == -1.0, state.previous_side == 1.0], axis=-1
        )
        clock = jnp.where(own, 1.0, -1.0) * (state.timer / self._timeout)[:, None]
        progress = jnp.broadcast_to((state.block / BLOCK)[:, None], clock.shape)
        privileged = jnp.concatenate(
            [
                joints[:, ::-1],
                state.filtered_vel[:, ::-1],
                mallet,
                clock[..., None],
                progress[..., None],
                state.violated.astype(jnp.float32),
            ],
            axis=-1,
        )
        reach = jnp.linalg.norm(puck - mallet[..., :2], axis=-1)
        return {
            "puck": puck,
            "mallet": mallet[..., :2],
            "reach": reach,
            "cost": cost,
            "violations": violations,
            "privileged": privileged,
        }

    def _referee(self, state: AirHockeyState) -> tuple[AirHockeyState, Array, Array]:
        puck_pos, puck_vel = state.qpos[:, self._puck], state.qvel[:, self._puck]
        x, y, _ = puck_pos.T
        vx = puck_vel[:, 0]
        same_side = jnp.sign(x) == state.previous_side
        timer = jnp.where(same_side, state.timer + 1, 0)
        previous_side = jnp.where(same_side, state.previous_side, -state.previous_side)
        timeout = (timer >= self._timeout) & (jnp.abs(x) >= CENTER_THRESHOLD)
        fault = jnp.stack(
            [timeout & (previous_side == -1.0), timeout & (previous_side == 1.0)],
            axis=-1,
        )
        faults = state.faults + fault
        conceded = fault & (faults % 3 == 0)
        score = state.score + conceded[:, ::-1]
        start_side = jnp.where(
            fault[:, 0], -1.0, jnp.where(fault[:, 1], 1.0, state.start_side)
        )
        goal = (
            (jnp.abs(x) > TABLE_LENGTH / 2.0)
            & (jnp.abs(y) <= GOAL_WIDTH / 2.0)
            & ~timeout
        )
        goals = jnp.stack(
            [goal & (x > TABLE_LENGTH / 2.0), goal & (x < -TABLE_LENGTH / 2.0)], axis=-1
        )
        score = score + goals
        start_side = jnp.where(
            goals[:, 0], -1.0, jnp.where(goals[:, 1], 1.0, start_side)
        )
        stuck = (jnp.abs(x) < CENTER_THRESHOLD) & (jnp.abs(vx) < STUCK_VELOCITY)
        boundary = (jnp.abs(x) > TABLE_LENGTH / 2.0) | (jnp.abs(y) > TABLE_WIDTH / 2.0)
        excessive = jnp.linalg.norm(puck_vel, axis=-1) > MAX_PUCK_SPEED
        terminated = goal | boundary | excessive | stuck | timeout
        points = (score - state.score).astype(jnp.float32)
        if self._every_fault:
            points = (
                goals.astype(jnp.float32) + fault[:, ::-1].astype(jnp.float32) / 3.0
            )
        reward = jnp.stack(
            [points[:, 0] - points[:, 1], points[:, 1] - points[:, 0]], axis=-1
        )
        state = state.replace(
            timer=timer,
            previous_side=previous_side,
            start_side=start_side,
            faults=faults,
            score=score,
        )
        outcome = {
            "goal": goal,
            "fault": timeout,
            "stuck": stuck & ~timeout,
            "out": boundary & ~goal & ~timeout,
            "speeding": excessive & ~boundary & ~timeout,
        }
        return state, reward, terminated, outcome

    def init(self, key: Key) -> tuple[AirHockeyState, Timestep]:
        n = self.num_envs
        zeros = lambda *shape, dtype=jnp.float32: jnp.zeros((n, *shape), dtype)
        state = AirHockeyState(
            qpos=zeros(self._default_qpos.size),
            qvel=zeros(self._default_qpos.size),
            warmstart=zeros(self._default_qpos.size),
            time=zeros(),
            previous_pos=zeros(2, NUM_JOINTS),
            previous_vel=zeros(2, NUM_JOINTS),
            previous_acc=zeros(2, NUM_JOINTS),
            command_pos=zeros(2, NUM_JOINTS),
            integral_error=zeros(2, NUM_JOINTS),
            filtered_vel=zeros(2, NUM_JOINTS),
            filtered_universal=zeros(2, 2),
            previous_universal=zeros(2, 2),
            ee=zeros(2, 3),
            timer=zeros(dtype=jnp.int32),
            previous_side=zeros(),
            start_side=zeros(),
            faults=zeros(2, dtype=jnp.int32),
            score=zeros(2, dtype=jnp.int32),
            steps=zeros(dtype=jnp.int32),
            block=zeros(dtype=jnp.int32),
            violated=zeros(2, 4, dtype=bool),
        )
        everyone = jnp.ones(n, bool)
        state = self._serve(key, state, everyone, ~everyone)
        flags = jnp.zeros((n, self.num_agents), bool)
        timestep = Timestep(
            obs=self._observe(state),
            reward=jnp.zeros((n, self.num_agents), jnp.float32),
            terminated=~flags,
            truncated=flags,
            info=self._info(
                state,
                jnp.zeros((n, self.num_agents)),
                jnp.zeros((n, self.num_agents, 4), jnp.float32),
            ),
        )
        return state, timestep

    def step(
        self, key: Key, state: AirHockeyState, action: Array
    ) -> tuple[AirHockeyState, Timestep]:
        n = self.num_envs
        arms = lambda leaf: leaf.reshape(2 * n, *leaf.shape[2:])
        physics = self._step(
            arms(action.reshape(n, 2, 2, NUM_JOINTS)),
            state.qpos,
            state.qvel,
            state.warmstart,
            state.time,
            arms(state.previous_pos),
            arms(state.previous_vel),
            arms(state.previous_acc),
            arms(state.command_pos),
            arms(state.integral_error),
            arms(state.filtered_vel),
            state.filtered_universal,
            state.previous_universal,
            state.ee,
        )
        (
            qpos,
            qvel,
            warmstart,
            time,
            *control,
            filtered_universal,
            previous_universal,
            ee,
        ) = physics
        (
            previous_pos,
            previous_vel,
            previous_acc,
            command_pos,
            integral_error,
            filtered_vel,
        ) = (leaf.reshape(n, 2, NUM_JOINTS) for leaf in control)
        state = state.replace(
            qpos=qpos,
            qvel=qvel,
            warmstart=warmstart,
            time=time,
            previous_pos=previous_pos,
            previous_vel=previous_vel,
            previous_acc=previous_acc,
            command_pos=command_pos,
            integral_error=integral_error,
            filtered_vel=filtered_vel,
            filtered_universal=filtered_universal,
            previous_universal=previous_universal,
            ee=ee,
            steps=state.steps + 1,
        )
        state, reward, terminated, outcome = self._referee(state)
        violation = constraints(state.qpos[:, self._joints], state.filtered_vel)
        if self._exact_cost:
            violations = violation.astype(jnp.float32)
            cost = jnp.sum((violation & ~state.violated) * PENALTY, axis=-1)
        else:
            overshoot = excess(state.qpos[:, self._joints], state.filtered_vel)
            violations = violation * (1.0 + jnp.log1p(overshoot))
            cost = jnp.sum(violations * PENALTY, axis=-1)
        violated = state.violated | violation
        block = state.block + 1
        closed = block >= BLOCK
        penalty = jnp.sum(violated * PENALTY, axis=-1)
        lox.log(
            {
                "air_hockey/penalty": jnp.where(closed[:, None], penalty, jnp.nan),
                **{
                    f"air_hockey/{name}": jnp.where(
                        closed[:, None], violated[..., index], jnp.nan
                    )
                    for index, name in enumerate(
                        ("joint_position", "joint_velocity", "end_effector", "link")
                    )
                },
            }
        )
        state = state.replace(
            block=jnp.where(closed, 0, block),
            violated=jnp.where(closed[:, None, None], False, violated),
        )
        truncated = ~terminated & (state.steps >= self._horizon)
        done = terminated | truncated
        lox.log(
            {
                f"air_hockey/{name}": jnp.where(done, flag, jnp.nan)
                for name, flag in outcome.items()
            }
        )
        state = self._serve(key, state, done, jnp.ones(n, bool))
        per_agent = lambda flag: jnp.broadcast_to(flag[:, None], (n, self.num_agents))
        return state, Timestep(
            obs=self._observe(state),
            reward=reward,
            terminated=per_agent(terminated),
            truncated=per_agent(truncated),
            info=self._info(state, cost, violations),
        )

    def observation_space(self) -> Space:
        return self._observation_space

    def action_space(self) -> Space:
        return self._action_space

    def time_limit(self) -> int:
        return self._horizon

    def render(
        self,
        state,
        height: int = 480,
        width: int = 640,
        distance: float = 3.6,
        elevation: float = -45.0,
        azimuth: float = 90.0,
    ) -> np.ndarray:
        state = getattr(state, "unwrapped", state)
        renderer, data = _renderer(self._mj_model, height, width)
        data.qpos[:] = np.asarray(state.qpos, np.float64)
        data.qvel[:] = 0.0
        mujoco.mj_forward(self._mj_model, data)
        renderer.update_scene(data, camera=_camera(distance, elevation, azimuth))
        return renderer.render()


@functools.cache
def _renderer(
    model: mujoco.MjModel, height: int, width: int
) -> tuple[mujoco.Renderer, mujoco.MjData]:
    return mujoco.Renderer(model, height=height, width=width), mujoco.MjData(model)


def _camera(distance: float, elevation: float, azimuth: float) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.0, 0.0, 0.0)
    camera.distance = distance
    camera.elevation = elevation
    camera.azimuth = azimuth
    return camera


def make(
    env_id: str = "tournament",
    num_envs: int = 1,
    device: str = "cuda:0",
    horizon: int = 1500,
    every_fault: bool = False,
    exact_cost: bool = False,
    nconmax: int = 16,
    njmax: int = 64,
):
    from air_hockey_challenge.framework import make_challenge_env

    if env_id != "tournament":
        raise ValueError(f"only the tournament is ported, not {env_id}")
    reference = make_challenge_env("tournament", num_envs=1, device=device)
    base = reference.base_env
    (term,) = base.action_manager._terms.values()
    simulator = Simulator(
        base.sim.mj_model,
        term._inverse_dynamics.mj_model,
        num_envs,
        nconmax=nconmax,
        njmax=njmax,
        device=device,
    )
    base.sim.cfg.apply_wp_opt(simulator.model.opt)
    simulator.capture()
    default_qpos = base.scene["air_hockey"].data.default_joint_pos[0].cpu().numpy()
    reference.close()
    return Batched(
        AirHockey(simulator, default_qpos, horizon, every_fault, exact_cost),
        num_envs=num_envs,
    )
