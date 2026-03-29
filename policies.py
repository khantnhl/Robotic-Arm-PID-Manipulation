import numpy as np
from pid import PID
from typing import Tuple
from collections import deque

# helpers
def quat_conjugate(q):
    """
    [Short Description]: Quaternion conjugate.
    [AI Declaration]: Generated using ChatGPT with the prompt: "Implement quaternion conjugate for (x, y, z, w) format; return (-x, -y, -z, w)."
    Args:
        q (np.ndarray): Quaternion in (x, y, z, w).
    Returns:
        np.ndarray: Conjugate quaternion (-x, -y, -z, w).
    Notes:
        None
    """
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

def quat_multiply(q1, q2):
    """
    [Short Description]: Quaternion multiplication (Hamilton product) for (x, y, z, w) format.
    [AI Declaration]: Generated using ChatGPT with the prompt: "Implement quaternion multiply for (x, y, z, w) quaternions; return q1 * q2."
    Args:
        q1 (np.ndarray): Quaternion (x, y, z, w).
        q2 (np.ndarray): Quaternion (x, y, z, w).
    Returns:
        np.ndarray: Product q = q1 * q2.
    Notes:
        None
    """
    x1, y1, z1, w1 = np.asarray(q1, dtype=np.float64)
    x2, y2, z2, w2 = np.asarray(q2, dtype=np.float64)
    # vector part
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    # scalar part
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    return np.array([x, y, z, w], dtype=np.float64)

def quat_to_rotmat(q):
    """
    [Short Description]: Convert quaternion (x, y, z, w) to 3x3 rotation matrix.
    [AI Declaration]: Generated using ChatGPT with the prompt: "Convert quaternion (x, y, z, w) to 3x3 rotation matrix; return identity if norm < 1e-8."
    Args:
        q (np.ndarray): Quaternion (x, y, z, w).
    Returns:
        np.ndarray: 3x3 rotation matrix.
    Notes:
        Returns identity if quaternion norm < 1e-8.
    """
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    # Rotation matrix from quaternion
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)
    return R

def quat_inverse(q):
    """
    [Short Description]: Quaternion inverse (conjugate for unit quaternions).
    [AI Declaration]: Generated using ChatGPT with the prompt: "Implement quaternion inverse for (x, y, z, w); use conjugate for unit quaternions."
    Args:
        q (np.ndarray): Quaternion in (x, y, z, w).
    Returns:
        np.ndarray: Inverse quaternion (-x, -y, -z, w).
    Notes:
        None
    """
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

def rotate_vec(q, v):
    """
    [Short Description]: Rotate 3D vector by quaternion using rotation matrix.
    [AI Declaration]: Generated using ChatGPT with the prompt: "Rotate 3D vector by quaternion (x, y, z, w) via rotation matrix; return v unchanged if quat norm < 1e-8."
    Args:
        q (np.ndarray): Quaternion (x, y, z, w).
        v (np.ndarray): 3D vector to rotate.
    Returns:
        np.ndarray: Rotated 3D vector.
    Notes:
        Returns v unchanged if quaternion norm < 1e-8.
    """
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return v
    q = q / n
    R = quat_to_rotmat(q)
    return R @ v

def quat_from_euler(roll, pitch, yaw):
    """
    [Short Description]: Build quaternion (x, y, z, w) from Euler angles in radians, ZYX order.
    [AI Declaration]: Generated using ChatGPT with the prompt: "Build quaternion (x, y, z, w) from Euler roll, pitch, yaw in radians; ZYX order."
    Args:
        roll (float): Roll angle in radians.
        pitch (float): Pitch angle in radians.
        yaw (float): Yaw angle in radians.
    Returns:
        np.ndarray: Quaternion (x, y, z, w).
    Notes:
        None
    """
    r, p, y = float(roll), float(pitch), float(yaw)
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    w = cr * cp * cy + sr * sp * sy
    return np.array([x, y, z, w], dtype=np.float64)

def quat_to_axis_angle(q):
    """
    [Short Description]: Convert unit quaternion (x, y, z, w) to axis-angle representation.
    [AI Declaration]: Generated using ChatGPT with the prompt: "Convert unit quaternion (x, y, z, w) to axis-angle; return (axis, angle) with axis unit 3-vector, angle radians; safe for near-zero norm or identity."
    Args:
        q (np.ndarray): Quaternion (x, y, z, w); normalized internally.
    Returns:
        tuple: (axis, angle). axis is unit 3-vector; angle in radians.
    Notes:
        Returns ([1,0,0], 0) if norm < 1e-10 or sin(half-angle) < 1e-8.
    """
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-10:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    x, y, z, w = (q / n)
    angle = 2.0 * np.arccos(np.clip(w, -1.0, 1.0))
    sin_h = np.sin(angle / 2.0)
    if np.abs(sin_h) < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    axis = np.array([x, y, z], dtype=np.float64) / sin_h
    return axis, angle

# Policies

class StackPolicy(object):
    """
    [Short Description]: pick cube A and stack it on cube B.

    Hover_A: Hover above cube A
    Descend_A: Descend to the grasp height
    Close: Close the gripper
    Lift: Lift the cube
    Hover_B: Hover above cube B
    Place: Place the cube on cube B
    Open: Open the gripper
    Retreat: Retreat to the home position
    """

    # States 
    HOVER_A   = "Hover_A"
    DESCEND_A = "Descend_A"
    CLOSE     = "Close"
    LIFT      = "Lift"
    HOVER_B   = "Hover_B"
    PLACE     = "Place"
    OPEN      = "Open"
    RETREAT   = "Retreat"

    def __init__(self, obs):
        """
        [Short Description]: Initialize StackPolicy instance from first observation.
        Args:
            obs (dict): Environment observation (robot0_eef_pos, robot0_gripper_qpos, cubeA_pos, cubeB_pos, **).
        Returns:
            None
        Notes:
            Sets heights, PID, gripper thresholds, and initial phase to HOVER_A.
        """

        # heights (tuned)
        self.hover_z = 0.18
        self.approach_z = 0.03
        self.grasp_z = -0.005
        self.lift_dz = 0.20
        self.place_extra = 0.005
        self.cube_h = 0.04

        # controls
        self.dt = 0.05
        self.max_dpos = 0.07

        # gripper cmd
        self.OPEN_GRIP = -1.0
        self.CLOSE_GRIP = 1.0

        # PID (position only)
        self.pid = PID(kp=10.0, ki=0.0, kd=1.5, target=np.zeros(3, dtype=np.float64))

        # hold orientation = do nothing
        self.hold_rot = np.zeros(3, dtype=np.float64)

        # initial state
        self.phase = self.HOVER_A

        # wait counter for state transitions
        self.wait = 0

        self.target_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        self.pid.reset(self.target_pos)

        # gripper "yo im done moving" 
        self.last_qpos = float(obs["robot0_gripper_qpos"][0])
        self.grip_moving = False
        self.pos_epsilon = 1e-4
        self.vel_epsilon = 1e-4
        self.open_threshold = 0.03
        self.close_threshold = 0.002

        # grasp verification
        self.cubeA_z0 = None
        self.lift_confirm_dz = 0.015
        self.step = 0
        self.debug_every = 20

    def _set_target(self, p):
        """
        [Short Description]: Set position target and reset PID.
        Args:
            p (array-like): 3D target position.
        Returns:
            None
        Notes:
            None
        """
        self.target_pos = np.asarray(p, dtype=np.float64)
        self.pid.reset(self.target_pos)

    def _grip_done(self, obs, open_cmd: bool):
        """
        [Short Description]: Check if gripper has reached open or closed goal (threshold or stall).
        Args:
            obs (dict): Environment observation (robot0_gripper_qpos, robot0_gripper_qvel).
            open_cmd (bool): True if commanding open, False if close.
        Returns:
            bool: True if gripper is done.
        Notes:
            Updates last_qpos. Done when threshold reached or (low velocity and small position change).
        """
        qpos = float(obs["robot0_gripper_qpos"][0])
        qvel = float(obs["robot0_gripper_qvel"][0])
        dq = abs(qpos - self.last_qpos)
        stalled = (abs(qvel) < self.vel_epsilon) and (dq < self.pos_epsilon)

        if open_cmd:
            done = (qpos >= self.open_threshold) or stalled
        else:
            done = (qpos <= self.close_threshold) or stalled

        self.last_qpos = qpos
        return done

    def _pos_close(self, obs, tolerance):
        """
        [Short Description]: Check if end-effector is within tolerance of target position.
        Args:
            obs (dict): Environment observation (robot0_eef_pos).
            tolerance (float): Distance tolerance (meters).
        Returns:
            bool: True if within tolerance.
        Notes:
            None
        """
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        return np.linalg.norm(self.target_pos - eef) < tolerance

    def _action(self, obs, grip):
        """
        [Short Description]: Compute 7D action (delta position, zero rotation, gripper) from PID and grip command.
        [AI Declaration]: Generated using Cursor AI with the prompt: 
        "help me write the action function for StackPolicy the idea is that we want to know how much to move the end effector to get to the target position"
        Args:
            obs (dict): Environment observation (robot0_eef_pos).
            grip (float): Gripper command (OPEN_GRIP or CLOSE_GRIP).
        Returns:
            np.ndarray: Action (7,) [dx, dy, dz, 0, 0, 0, grip].
        Notes:
            Position delta clipped to max_dpos; rotation held at zero.
        """
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        dpos = self.pid.update(eef, self.dt)

        # clip position delta to max_dpos. why? bc if we dont we can overshoot the target
        dpos = np.clip(dpos, -self.max_dpos, self.max_dpos)
        return np.concatenate([dpos, self.hold_rot, np.array([grip], dtype=np.float64)])

    def _debug(self, obs, grip):
        """
        [Short Description]: Print debug info periodically (phase, error, heights, grip).
        [AI Declaration]: Generated using Cursor AI with the prompt: "Write me detailed comprehensive debug function for StackPolicy"
        Args:
            obs (dict): Environment observation (robot0_eef_pos, cubeA_pos, cubeB_pos).
            grip (float): Current gripper command.
        Returns:
            None
        Notes:
            Prints every debug_every steps only.
        """
        if self.step % self.debug_every != 0:
            return
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        cubeA = np.asarray(obs["cubeA_pos"], dtype=np.float64)
        cubeB = np.asarray(obs["cubeB_pos"], dtype=np.float64)
        err = float(np.linalg.norm(self.target_pos - eef))
        g = "OPEN" if grip < 0 else "CLOSE"
        print(f"[step {self.step:4d}] phase={self.phase:8s} err={err:0.4f} "
              f"target_z={self.target_pos[2]:0.3f} eef_z={eef[2]:0.3f} "
              f"cubeA_z={cubeA[2]:0.3f} cubeB_z={cubeB[2]:0.3f} grip={g}")

    def get_action(self, obs):
        """
        [Short Description]: Compute 7D action (hover, descend, close, lift, place, open, retreat).
        Args:
            obs (dict): Environment observation (robot0_eef_pos, gripper, cubeA_pos, cubeB_pos).
        Returns:
            np.ndarray: Action (7,) [dx, dy, dz, droll, dpitch, dyaw, gripper].
        Notes:
            Uses _action and _debug internally; transitions based on _pos_close and _grip_done.
        """
        self.step += 1

        # get cube positions
        cubeA = np.asarray(obs["cubeA_pos"], dtype=np.float64)
        cubeB = np.asarray(obs["cubeB_pos"], dtype=np.float64)

        grip = self.OPEN_GRIP  # default

        if self.phase == self.HOVER_A:
            """
            hover above cube A
            set the target position to the cube A position + the hover height
            check if the end effector is within 0.03 meters of the target position
            if it is, we transition to next state: DESCEND_A state    
            """
            grip = self.OPEN_GRIP
            tgt = cubeA + np.array([0.0, 0.0, self.hover_z])
            self._set_target(tgt)
            if self._pos_close(obs, 0.03):
                self.phase = self.DESCEND_A

        elif self.phase == self.DESCEND_A:
            """
            go down by setting the target position to the cube A position + the grasp height
            check if the end effector is within 0.02 meters of the target position
            if it is, we transition to next state: CLOSE     
            """
            grip = self.OPEN_GRIP
            tgt = cubeA + np.array([0.0, 0.0, self.grasp_z])
            self._set_target(tgt)
            if self._pos_close(obs, 0.02):
                self.phase = self.CLOSE
                self.wait = 0

        elif self.phase == self.CLOSE:
            """
            check gripper and lift
            """
            grip = self.CLOSE_GRIP
            done = self._grip_done(obs, open_cmd=False)
            self.wait += 1

            # once gripper done (or after small timeout), lift
            if done or self.wait > 20:
                self.phase = self.LIFT
                self.cubeA_z0 = float(obs["cubeA_pos"][2])
                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                self._set_target(eef + np.array([0.0, 0.0, self.lift_dz]))

        elif self.phase == self.LIFT:
            """
            check if the cube has risen by the lift_confirm_dz
            if it has, we transition to next state: HOVER_B state
            if it has not, retry
            """
            grip = self.CLOSE_GRIP
            # confirm cube actually rises (prevents "lift but not grasped")
            dz = float(obs["cubeA_pos"][2]) - (self.cubeA_z0 if self.cubeA_z0 is not None else float(obs["cubeA_pos"][2]))
            if dz < self.lift_confirm_dz and self.wait < 30:
                self.wait += 1
            if self._pos_close(obs, 0.03):
                # if lift didn't bring cube up, retry descend+close
                if dz < self.lift_confirm_dz:
                    self.phase = self.DESCEND_A
                else:
                    self.phase = self.HOVER_B

        elif self.phase == self.HOVER_B:
            """
            hover above cube B
            set the target position to the cube B position + the hover height
            check if the end effector is within 0.03 meters of the target position
            if it is, we transition to next state: PLACE state    
            """
            grip = self.CLOSE_GRIP
            tgt = cubeB + np.array([0.0, 0.0, self.hover_z])
            self._set_target(tgt)
            if self._pos_close(obs, 0.03):
                self.phase = self.PLACE

        elif self.phase == self.PLACE:
            """
            place the cube on cube B
            set the target position to the cube B position + the place height
            check if the end effector is within 0.02 meters of the target position
            if it is, we transition to next state: OPEN state    
            """
            grip = self.CLOSE_GRIP
            place_z = cubeB[2] + self.cube_h + self.place_extra
            tgt = np.array([cubeB[0], cubeB[1], place_z], dtype=np.float64)
            self._set_target(tgt)

            if self._pos_close(obs, 0.02):
                self.phase = self.OPEN
                self.wait = 0

        elif self.phase == self.OPEN:
            """
            open the gripper
            check if the gripper is done opening
            if it is, we transition to next state: RETREAT state
            if it is not, we retry
            """
            grip = self.OPEN_GRIP
            done = self._grip_done(obs, open_cmd=True)

            # for debugging 
            self.wait += 1

            if done or self.wait > 20:
                self.phase = self.RETREAT
                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                self._set_target(eef + np.array([0.0, 0.0, 0.25]))

        elif self.phase == self.RETREAT:
            grip = self.OPEN_GRIP

        # computes the action to take based on the current state and the observation
        action = self._action(obs, grip)

        self._debug(obs, grip)
        return action

class NutAssemblyPolicy(object):
    """
    [Short Description]: FSM policy to pick square/round nuts and place them on pegs.

    ALIGN_YAW: Align the end effector with the peg
    GO_HANDLE_HIGH: Go to the handle high position
    GO_HANDLE_LOW: Go to the handle low position
    CLOSE_GRIP: Close the gripper
    LIFT: Lift the nut
    TURN_TO_PEG: Turn to the peg
    GO_PEG_HIGH: Go to the peg high position
    INSERT: Insert the nut into the peg
    OPEN_GRIP: Open the gripper
    RESET_HOME: Reset the home position
    SWITCH_NUT: Switch the nut

    Notes:
        Uses position PID, yaw control, handle-point logic, and gripper stalling.
    """

    ALIGN_YAW      = "ALIGN_YAW"
    GO_HANDLE_HIGH = "GO_HANDLE_HIGH"
    GO_HANDLE_LOW  = "GO_HANDLE_LOW"
    CLOSE_GRIP     = "CLOSE_GRIP"
    LIFT           = "LIFT"
    TURN_TO_PEG    = "TURN_TO_PEG"
    GO_PEG_HIGH    = "GO_PEG_HIGH"
    INSERT         = "INSERT"
    OPEN_GRIP      = "OPEN_GRIP"
    RESET_HOME     = "RESET_HOME"
    SWITCH_NUT     = "SWITCH_NUT"

    # Peg positions
    PEG_POSITIONS = [
        np.array([0.23, 0.1, 0.85], dtype=np.float64),   # Square peg
        np.array([0.23, -0.1, 0.85], dtype=np.float64),  # Round peg
    ]

    def __init__(self, obs):
        """
        [Short Description]: Initialize NutAssemblyPolicy from first observation.

        Args:
            obs (dict): Environment observation (robot0_eef_pos, robot0_eef_quat, nut/peg data).
        Returns:
            None
        Notes:
            Sets PID, gripper FSM, handle/peg tunables, and initial state ALIGN_YAW.
        """
        self.initial_eef_pos  = np.array(obs["robot0_eef_pos"], dtype=np.float64)
        self.initial_eef_quat = np.array(obs["robot0_eef_quat"], dtype=np.float64)

        # convert the initial quaternion to a yaw angle
        # the initial yaw angle is the yaw angle of the end effector 
        self.initial_yaw = self.yaw_from_quat(self.initial_eef_quat)
        self.yaw_setpoint = self.initial_yaw

        self.pid = PID(kp=1.8, ki=0.0, kd=1.2, target=self.initial_eef_pos.copy())
        self.max_dpos = 0.4

        #  state machine variables
        self.current_gripper_command_value = -1
        self._grip_reset(obs)

        # Placement variables
        self.nut_center_to_gripper_offset_vector = None

        # choose which nut to process first
        self.is_processing_round_nut_first = True
        self.current_finite_state_machine_state = self.ALIGN_YAW

        # Tunables variables
        self.handle_offset = 0.07
        self.travel_z = 1.00
        self.insert_z = 0.90
        self.max_dpos_approach = 0.07   # slower near nut/peg for smooth approach
        self.grasp_preparation_settle_steps_required = 8           # wait this many steps at handle low before closing
        self.position_command_smoothing_factor = 0.5            #  (0=no smooth, 1=fully smooth)
        self._previous_position_delta_command = np.zeros(3, dtype=np.float64)
        self._previous_finite_state_machine_state = None
        self._grasp_preparation_settle_counter = 0
        self._frozen_grasp_position_target = None  # fixed target during approach/grasp

    # Utilities
    def wrap_pi(self, a):
        """
        [Short Description]: Wrap angle to [-pi, pi).
        [AI Declaration]: Generated using Cursor AI with the prompt: "write me the wrap_pi function for NutAssemblyPolicy to wrap the angle to the range [-pi, pi)"
        Args:
            a (float): Angle in radians.
        Returns:
            float: Angle in [-pi, pi).
        Notes:
            None
        """
        return (a + np.pi) % (2*np.pi) - np.pi

    def yaw_from_quat(self, quat):
        """
        [Short Description]: Extract yaw angle from quaternion (x, y, z, w).
        [AI Declaration]: Generated using ChatGPT AI with the prompt: "write me the yaw_from_quat function for NutAssemblyPolicy to extract the yaw angle from the quaternion"
        Args:
            quat (array-like): Quaternion (x, y, z, w).
        Returns:
            float: Yaw in radians.
        Notes:
            None
        """
        x,y,z,w = quat
        return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

    def compute_handle_point(self, obj_pos, obj_quat, handle_offset):
        """
        [Short Description]: Compute grasp point as object position plus offset along object +X in world.
        [AI Declaration]: Generated using Cursor AI with the prompt: "help me with math for the compute_handle_point function for NutAssemblyPolicy 
        which is to compute the handle point as the object position plus the offset along the object +X in world coordinates"
        
        Args:
            obj_pos (np.ndarray): Object center position.
            obj_quat (np.ndarray): Object orientation quaternion.
            handle_offset (float): Signed offset along local +X.
        Returns:
            np.ndarray: 3D handle point in world frame.
        Notes:
            Uses rotate_vec to transform local [1,0,0] by obj_quat.
        """
        local = np.array([1.0, 0.0, 0.0])
        off_world = rotate_vec(obj_quat, handle_offset * local)
        return obj_pos + off_world

    # Gripper logic
    def _grip_reset(self, obs):
        """
        [Short Description]: Reset gripper FSM state and thresholds.
        
        Args:
            obs (dict): Environment observation (robot0_gripper_qpos).
        Returns:
            None
        Notes:
            Sets open/close thresholds, settle/timeout params, and previous joint position.
        """
        self.gripper_fully_open_position_threshold = 0.03
        self.gripper_fully_closed_position_threshold = 0.003
        self.gripper_position_change_epsilon = 5e-5
        self.gripper_velocity_epsilon = 5e-4
        self.gripper_settle_frame_count_required = 2
        self.gripper_action_timeout_maximum_steps = 25

        self.gripper_action_step_counter = 0
        self.gripper_is_currently_moving = False
        self.gripper_motion_has_started = False
        self.gripper_stationary_frame_counter = 0
        self.previous_gripper_joint_position = float(obs["robot0_gripper_qpos"][0])

    def _gripper_command(self, obs, open_cmd: bool):
        """
        [Short Description]: Run gripper FSM; return command and whether actuation is complete.
        to check if the gripper is moving and if it is done

        Args:
            obs (dict): Environment observation (robot0_gripper_qpos, robot0_gripper_qvel).
            open_cmd (bool): True for open, False for close.
        Returns:
            tuple: (grip_value, grip_done_bool). grip_value is -1 or 1; grip_done_bool True when done.
        Notes:
            Done on threshold reach, stall (low velocity + small position change), or timeout.
        """
        self.current_gripper_command_value = -1 if open_cmd else 1

        if not self.gripper_is_currently_moving:
            self.gripper_is_currently_moving = True
            self.gripper_motion_has_started = True
            self.gripper_action_step_counter = 0
            self.gripper_stationary_frame_counter = 0
            self.previous_gripper_joint_position = float(obs["robot0_gripper_qpos"][0])

        current_gripper_joint_position = float(obs["robot0_gripper_qpos"][0])
        current_gripper_joint_velocity = float(obs["robot0_gripper_qvel"][0])
        gripper_position_change = abs(current_gripper_joint_position - self.previous_gripper_joint_position)

        # fast done if threshold reached
        if open_cmd and current_gripper_joint_position >= self.gripper_fully_open_position_threshold:
            self.gripper_is_currently_moving = False
        if (not open_cmd) and current_gripper_joint_position <= self.gripper_fully_closed_position_threshold:
            self.gripper_is_currently_moving = False

        # motion start latch
        if self.gripper_motion_has_started and gripper_position_change > self.gripper_position_change_epsilon:
            self.gripper_motion_has_started = False

        # stall detect
        gripper_is_stationary = (abs(current_gripper_joint_velocity) < self.gripper_velocity_epsilon) and (gripper_position_change < self.gripper_position_change_epsilon)
        self.gripper_stationary_frame_counter = self.gripper_stationary_frame_counter + 1 if gripper_is_stationary else 0
        if (not self.gripper_motion_has_started) and (self.gripper_stationary_frame_counter >= self.gripper_settle_frame_count_required):
            self.gripper_is_currently_moving = False

        # timeout
        self.gripper_action_step_counter += 1
        if self.gripper_action_step_counter >= self.gripper_action_timeout_maximum_steps:
            self.gripper_is_currently_moving = False

        self.previous_gripper_joint_position = current_gripper_joint_position
        gripper_action_completed = (not self.gripper_is_currently_moving)
        return self.current_gripper_command_value, gripper_action_completed

    def _pos_action(self, obs, max_dpos_cap=None):
        """
        [Short Description]: Compute position delta from PID and clip to max_dpos (or cap).

        Args:
            obs (dict): Environment observation (robot0_eef_pos).
            max_dpos_cap (float | None): Optional cap on |dpos|; uses max_dpos if None.
        Returns:
            np.ndarray: 3D position delta.
        Notes:
            None            
        """

        eef = np.array(obs["robot0_eef_pos"], dtype=np.float64)

        cap = max_dpos_cap if max_dpos_cap is not None else self.max_dpos
        dpos = self.pid.update(eef, dt=1.0)
        return np.clip(dpos, -cap, cap)

    def _yaw_action(self, obs, desired_yaw_angle):
        """
        [Short Description]: Compute axis-angle rotation delta to reach desired yaw; report if reached.

        Args:
            obs (dict): Environment observation (robot0_eef_quat).
            desired_yaw_angle (float): Target yaw in radians.
        Returns:
            tuple: (rotation_delta_3d, yaw_target_reached). rotation_delta_3d is [0,0,dz] for yaw.
        Notes:
            Uses wrap_pi and square-ish symmetry fold; clipped to ±0.2. Reached when |error| < 0.05.
            the idea is that we want to know the rotation delta command to reach the desired yaw angle
            and we want to know if the yaw target is reached
        """
        current_end_effector_quaternion = obs["robot0_eef_quat"]
        current_yaw_angle = self.yaw_from_quat(current_end_effector_quaternion)
        yaw_angle_error = self.wrap_pi(desired_yaw_angle - current_yaw_angle)

        # square-ish symmetry fold
        if yaw_angle_error > np.pi/2: yaw_angle_error -= np.pi
        if yaw_angle_error < -np.pi/2: yaw_angle_error += np.pi

        if abs(yaw_angle_error) < 0.05:
            return np.zeros(3), True
        rotation_delta_command = np.clip(1.2 * yaw_angle_error, -0.2, 0.2)
        return np.array([0.0, 0.0, rotation_delta_command]), False

    # Task selection
    def _current_objects(self, obs):
        """
        [Short Description]: Return nut pos/quat, peg pos, and obs key for current nut (round vs square).

        Args:
            obs (dict): Environment observation (RoundNut_pos, RoundNut_quat, SquareNut_pos, SquareNut_quat).
        Returns:
            tuple: (nut_pos, nut_quat, peg_pos, key). key is nut-to-eef obs key for relative pose.
        Notes:
            Peg positions from PEG_POSITIONS; round vs square determined by is_processing_round_nut_first.
        """
        if self.is_processing_round_nut_first:
            nut_pos  = np.array(obs["RoundNut_pos"], dtype=np.float64)
            nut_quat = np.array(obs["RoundNut_quat"], dtype=np.float64)
            peg_pos  = self.PEG_POSITIONS[1].copy()  # Round peg (index 1)
            key = "RoundNut_to_robot0_eef_pos"
        else:
            nut_pos  = np.array(obs["SquareNut_pos"], dtype=np.float64)
            nut_quat = np.array(obs["SquareNut_quat"], dtype=np.float64)
            peg_pos  = self.PEG_POSITIONS[0].copy()  # Square peg (index 0)
            key = "SquareNut_to_robot0_eef_pos"
        return nut_pos, nut_quat, peg_pos, key


    def get_action(self, obs):
        """
        [Short Description]: Compute 7D action for NutAssembly FSM (align yaw, handle high/low, close, lift, turn, peg, insert, open, reset, switch).

        [AI Declaration]: High level idea/logical flow is mine but I used Claude AI to debug and fix errors.

        Args:
            obs (dict): Environment observation (robot state, nut/peg poses, gripper).
        Returns:
            np.ndarray: Action (7,) [dx, dy, dz, droll, dpitch, dyaw, gripper].
        Notes:
            Uses _pos_action, _yaw_action, _gripper_command; transitions on position/yaw/gripper done.
        """
        eef_pos  = np.array(obs["robot0_eef_pos"], dtype=np.float64)

        nut_pos, nut_quat, peg_pos, key = self._current_objects(obs)

        # Transition detection: reset dpos smoothing when state changes
        state_machine_just_transitioned = self._previous_finite_state_machine_state is not None and self._previous_finite_state_machine_state != self.current_finite_state_machine_state
        if state_machine_just_transitioned:
            self._previous_position_delta_command = np.zeros(3, dtype=np.float64)
        self._previous_finite_state_machine_state = self.current_finite_state_machine_state

        # defaults
        action = np.zeros(7, dtype=np.float64)
        desired_end_effector_position = None
        desired_yaw_angle = self.yaw_setpoint
        requires_position_control = requires_yaw_control = requires_gripper_action = False
        gripper_should_be_open = None  # None = hold

        # State logic 
        """
        idea here is to compute the desired end effector position and yaw angle for the current state
        and then to compute the action to reach the desired end effector position and yaw angle
        """
        if self.current_finite_state_machine_state == self.ALIGN_YAW:
            desired_yaw_angle = self.yaw_from_quat(nut_quat)
            self.yaw_setpoint = desired_yaw_angle
            requires_yaw_control = True

            if requires_yaw_control:
                rotation_delta_command, yaw_target_reached = self._yaw_action(obs, desired_yaw_angle)
                action[3:6] = rotation_delta_command
                action[6] = self.current_gripper_command_value
                if yaw_target_reached:
                    self.current_finite_state_machine_state = self.GO_HANDLE_HIGH
                return action

        if self.current_finite_state_machine_state == self.GO_HANDLE_HIGH:
            desired_end_effector_position = self.compute_handle_point(nut_pos, nut_quat, self.handle_offset)
            desired_end_effector_position[2] = self.travel_z
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.GO_HANDLE_LOW:
            desired_end_effector_position = self.compute_handle_point(nut_pos, nut_quat, self.handle_offset)
            desired_end_effector_position[2] = nut_pos[2]
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.CLOSE_GRIP:
            gripper_should_be_open = False
            requires_gripper_action = True
            # hold position at grasp point while closing (smoother, less drift)
            desired_end_effector_position = self.compute_handle_point(nut_pos, nut_quat, self.handle_offset)
            desired_end_effector_position[2] = nut_pos[2]
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.LIFT:
            desired_end_effector_position = self.initial_eef_pos.copy()
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.TURN_TO_PEG:
            desired_yaw_angle = self.wrap_pi(self.initial_yaw + np.pi)
            self.yaw_setpoint = desired_yaw_angle
            self.nut_center_to_gripper_offset_vector = None
            requires_yaw_control = True

        elif self.current_finite_state_machine_state == self.GO_PEG_HIGH:
            desired_end_effector_position = self.compute_handle_point(peg_pos, nut_quat, self.handle_offset)
            desired_end_effector_position[2] = self.travel_z
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.INSERT:
            desired_end_effector_position = self.compute_handle_point(peg_pos, nut_quat, self.handle_offset)
            desired_end_effector_position[2] = self.insert_z
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.OPEN_GRIP:
            gripper_should_be_open = True
            requires_gripper_action = True

        elif self.current_finite_state_machine_state == self.RESET_HOME:
            desired_end_effector_position = self.initial_eef_pos.copy()
            requires_position_control = True

        elif self.current_finite_state_machine_state == self.SWITCH_NUT:
            self.is_processing_round_nut_first = not self.is_processing_round_nut_first
            self.current_finite_state_machine_state = self.ALIGN_YAW

        # Reset PID only on transition; snapshot target for approach/grasp
        approach_states = {self.GO_HANDLE_HIGH, self.GO_HANDLE_LOW, self.CLOSE_GRIP, self.INSERT}
        if state_machine_just_transitioned and self.current_finite_state_machine_state == self.GO_HANDLE_LOW:
            self._frozen_grasp_position_target = self.compute_handle_point(nut_pos, nut_quat, self.handle_offset)
            self._frozen_grasp_position_target[2] = float(nut_pos[2])
            self.pid.reset(self._frozen_grasp_position_target)
        elif state_machine_just_transitioned and requires_position_control and self.current_finite_state_machine_state not in (self.GO_HANDLE_LOW, self.CLOSE_GRIP):
            self.pid.reset(desired_end_effector_position)

        # Use snapshot for LOW/CLOSE so we don't chase nut jitter
        if self.current_finite_state_machine_state in (self.GO_HANDLE_LOW, self.CLOSE_GRIP) and self._frozen_grasp_position_target is not None:
            desired_end_effector_position = self._frozen_grasp_position_target

        # Execute primitives + decide done
        position_target_reached = True
        if requires_position_control and desired_end_effector_position is not None:
            maximum_position_delta_clip_value = self.max_dpos_approach if self.current_finite_state_machine_state in approach_states else self.max_dpos
            unfiltered_position_delta_command = self._pos_action(obs, max_dpos_cap=maximum_position_delta_clip_value)
            position_delta_command = self.position_command_smoothing_factor * self._previous_position_delta_command + (1.0 - self.position_command_smoothing_factor) * unfiltered_position_delta_command
            self._previous_position_delta_command = position_delta_command
            action[0:3] = position_delta_command
            position_target_reached = np.linalg.norm(desired_end_effector_position - eef_pos) < 0.015

        yaw_target_reached = True
        if requires_yaw_control:
            rotation_delta_command, yaw_target_reached = self._yaw_action(obs, desired_yaw_angle)
            action[3:6] = rotation_delta_command

        gripper_action_completed = True
        if requires_gripper_action and gripper_should_be_open is not None:
            gripper_command_value, gripper_action_completed = self._gripper_command(obs, open_cmd=gripper_should_be_open)
            action[6] = gripper_command_value
        else:
            action[6] = self.current_gripper_command_value

        # wait at handle low position before closing gripper
        if self.current_finite_state_machine_state == self.GO_HANDLE_LOW:
            if position_target_reached:
                self._grasp_preparation_settle_counter = min(self._grasp_preparation_settle_counter + 1, self.grasp_preparation_settle_steps_required + 1)
            else:
                self._grasp_preparation_settle_counter = 0

        # State transitions
        """
        if we are at the GO_HANDLE_HIGH state and the position target is reached meaning the end effector is at the handle high position, we transition to the GO_HANDLE_LOW state
        if we are at the GO_HANDLE_LOW state and the position target is reached and the settle counter is greater than or equal to the required settle steps, we transition to the CLOSE_GRIP state
        if we are at the CLOSE_GRIP state and the gripper action is completed, we transition to the LIFT state
        if we are at the LIFT state and the position target is reached, we transition to the TURN_TO_PEG state
        if we are at the TURN_TO_PEG state and the yaw target is reached, we transition to the GO_PEG_HIGH state
        if we are at the GO_PEG_HIGH state and the position target is reached, we transition to the INSERT state
        if we are at the INSERT state and the position target is reached, we transition to the OPEN_GRIP state
        if we are at the OPEN_GRIP state and the gripper action is completed, we transition to the RESET_HOME state
        if we are at the RESET_HOME state and the position target is reached, we transition to the SWITCH_NUT state
        """
        if self.current_finite_state_machine_state == self.GO_HANDLE_HIGH and position_target_reached:
            self.current_finite_state_machine_state = self.GO_HANDLE_LOW
            self._grasp_preparation_settle_counter = 0
        elif self.current_finite_state_machine_state == self.GO_HANDLE_LOW and position_target_reached and self._grasp_preparation_settle_counter >= self.grasp_preparation_settle_steps_required:
            self.current_finite_state_machine_state = self.CLOSE_GRIP
        elif self.current_finite_state_machine_state == self.CLOSE_GRIP and gripper_action_completed:
            if self.nut_center_to_gripper_offset_vector is None:
                self.nut_center_to_gripper_offset_vector = np.array(obs[key], dtype=np.float64)
            self.current_finite_state_machine_state = self.LIFT
        elif self.current_finite_state_machine_state == self.LIFT and position_target_reached:
            self.current_finite_state_machine_state = self.TURN_TO_PEG
        elif self.current_finite_state_machine_state == self.TURN_TO_PEG and yaw_target_reached:
            self.current_finite_state_machine_state = self.GO_PEG_HIGH
        elif self.current_finite_state_machine_state == self.GO_PEG_HIGH and position_target_reached:
            self.current_finite_state_machine_state = self.INSERT
        elif self.current_finite_state_machine_state == self.INSERT and position_target_reached:
            self.current_finite_state_machine_state = self.OPEN_GRIP
        elif self.current_finite_state_machine_state == self.OPEN_GRIP and gripper_action_completed:
            self.current_finite_state_machine_state = self.RESET_HOME
        elif self.current_finite_state_machine_state == self.RESET_HOME and position_target_reached:
            self.current_finite_state_machine_state = self.SWITCH_NUT

        return action


class DoorPolicy(object):
    """
    [Short Description]: 
    Finite-state machine that opens a door using PID position control, quaternion-based rotation, and a small gripper FSM.
    MOVE_TO_SIDE: Move end-effector near the door handle.
    DESCEND_TO_HANDLE: Lower to handle height while keeping alignment.
    ENGAGE_HANDLE: engage with the handle so the gripper is properly positioned.
    SECURE_GRIP: Close gripper and wait until the grasp is stable or complete.
    PRESS_AND_ROTATE: Press into the handle and rotate the eef to unlatch the door using quaternion servo.
    PREP_PULL: Retract slightly to set up a pulling geometry.
    EXECUTE_SWEEP: Pull the door open along an arc trajectory that matches the hinge motion.
    
    Control:
    Translation = PID toward target waypoints
    Rotation = proportional quaternion servo
    Gripper = embedded FSM with stability checks
    Transitions: Advance only when position/rotation/grip conditions are satisfied (with hold counts and timeouts)
    
    Notes:
        Uses position PID, quaternion rotation, config-driven approach/press/retract/sweep, and embedded gripper FSM.
    """

    # ---- States ----
    MOVE_TO_SIDE = "MOVE_TO_SIDE"
    DESCEND_TO_HANDLE = "DESCEND_TO_HANDLE"
    ENGAGE_HANDLE = "ENGAGE_HANDLE"
    SECURE_GRIP = "SECURE_GRIP"
    PRESS_AND_ROTATE = "PRESS_AND_ROTATE"
    PREP_PULL = "PREP_PULL"
    EXECUTE_SWEEP = "EXECUTE_SWEEP"

    def __init__(self, obs, kp=2.0, ki=0.05, kd=0.8, max_output=0.38, dt=1/20):
        """
        [Short Description]: Initialize DoorPolicy from first observation 
        Args:
            obs (dict): Environment observation (robot0_eef_pos, robot0_eef_quat, handle_pos).
            kp (float): PID proportional gain.
            ki (float): PID integral gain.
            kd (float): PID derivative gain.
            max_output (float): Clip on position PID output.
            dt (float): Control timestep (seconds).

        Returns:
            None
        Notes:
            Sets FSM to MOVE_TO_SIDE, config (offsets, tolerances, sweep), and gripper FSM state.
        """
        # time
        self.time_step = 0
        self.state_timer = 0
        self.max_state_duration = 200
        self.dt = float(dt)

        # state machine
        self.current_state = self.MOVE_TO_SIDE
        self.state_entry_time = 0

        # initial pose of the end effector position and orientation
        self.home_position = np.array(obs["robot0_eef_pos"], dtype=np.float64)
        self.home_orientation = np.array(obs["robot0_eef_quat"], dtype=np.float64)

        # PID position controller
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_output = float(max_output)

        # initialize PID position controller
        self.pos_pid = PID(kp=kp, ki=ki, kd=kd, target=self.home_position.copy())

        # rotation servo parameters
        self.rot_stiffness = 1.8
        self.rot_max_angular_vel = 0.18
        self.rot_error_mag = np.inf
        self.base_quat_for_pitch = None  # used by "set pitch target"

        # caches for past waypoints
        """
        wrote with help from Cursor AI
        dictionary that stores the waypoints for the last 8 steps
        waypoints are the positions of the end effector at the last 8 steps
        waypoints are used to calculate the error between the current position and the target position
        error is used to calculate the convergence history
        convergence history used to determine if the end effector has converged to the target position
        """
        self.waypoint_cache = {}
        self.sweep_waypoints = None
        self.sweep_index = 0
        self.pivot_point = None
        
        # the z-coordinate of the start_pos to lock the altitude of the end effector because we want to keep the end effector at the same height as the start_pos
        self.locked_altitude = None 
        self._stopped_steps = 0  # steps outputting stop in EXECUTE_SWEEP
        self._press_rotate_hold_count = 0  # consecutive steps converged in PRESS_AND_ROTATE
        self._prep_pull_hold_count = 0    # consecutive steps converged in PREP_PULL

        # convergence history
        """
        wrote with help from Cursor AI
        queue that stores the error between the current position and the target position for the last 8 steps
        """
        self.convergence_history = deque(maxlen=8)

        self.config = {
            "side_approach_offset": np.array([0.0, 0.25, 0.15]),
            "descent_offset":       np.array([0.0, -0.03, 0.0]),
            "press_displacement":   np.array([0.09, -0.12, -0.22]), 
            "prep_retraction":      0.30, # move the end effector back by 30 cm
            "sweep_radius":         0.38, # the radius of the arc trajectory
            "sweep_angle_range":    95.0,   # the angle of the door that we want to open
            "sweep_segments":       25,

            "position_threshold":   0.025, # the threshold for the position error
            "rotation_threshold":   0.08, # the threshold for the rotation error

            "press_rotate_pos_tolerance": 0.03,   # position must be within 3 cm
            "press_rotate_rot_tolerance": 0.10,   # rotation within 10 degrees
            "press_rotate_hold_steps":    25,     # hold converged for this many steps before "ready to pull"
            "press_rotate_timeout":       350,    # fallback only
            "press_rotate_max_output":    0.18,   # slower position during press+rotate (default 0.38)
            "press_rotate_rot_max":       0.09,   # slower rotation during press+rotate (default 0.18)

            "prep_pull_pos_tolerance":    0.03,   # position within 3 cm before prep done
            "prep_pull_hold_steps":       20,     # hold at retract target before EXECUTE_SWEEP
            "prep_pull_timeout":          200,    # fallback only

            "gripper_open":   -1.0,
            "gripper_closed":  1.0,
        }

        # gripper FSM
        self.grip_state = "idle"
        self.grip_frames_stable = 0
        self.grip_frames_active = 0
        self.grip_position_history = deque(maxlen=6)
        self.grip_velocity_history = deque(maxlen=4)

        self.grip_open_threshold = 0.035
        self.grip_closed_threshold = 0.004
        self.grip_stability_frames_required = 4
        self.grip_max_actuation_frames = 35
        self.grip_velocity_threshold = 6e-4
        self.grip_position_change_threshold = 8e-5


    def get_action(self, obs):
        """
        [Short Description]: Compute 7D action for door FSM (position PID + quat servo + gripper).
        Args:
            obs (dict): Environment observation (robot0_eef_pos, robot0_eef_quat, handle_pos, gripper).
        Returns:
            np.ndarray: Action (7,) [dx, dy, dz, droll, dpitch, dyaw, gripper].
        Notes:
            Dispatches to state executors; runs _check_state_transition each step.
        """
        self.time_step += 1
        self.state_timer += 1

        eef_pos = np.array(obs["robot0_eef_pos"], dtype=np.float64)
        eef_quat = np.array(obs["robot0_eef_quat"], dtype=np.float64)
        handle_pos = np.array(obs["handle_pos"], dtype=np.float64)

        action = np.zeros(7, dtype=np.float64)

        
        if self.current_state == self.MOVE_TO_SIDE:
            action = self._execute_move_to_side(eef_pos, handle_pos, action)

        elif self.current_state == self.DESCEND_TO_HANDLE:
            action = self._execute_descend(eef_pos, handle_pos, action)

        elif self.current_state == self.ENGAGE_HANDLE:
            action = self._execute_engage(eef_pos, handle_pos, action)

        elif self.current_state == self.SECURE_GRIP:
            action = self._execute_secure_grip(obs, eef_pos, handle_pos, action)

        elif self.current_state == self.PRESS_AND_ROTATE:
            action = self._execute_press_rotate(obs, eef_pos, eef_quat, handle_pos, action)

        elif self.current_state == self.PREP_PULL:
            action = self._execute_prep_pull(eef_pos, action)

        elif self.current_state == self.EXECUTE_SWEEP:
            action = self._execute_sweep(eef_pos, action)

        # transitions
        self._check_state_transition(eef_pos, eef_quat, obs)

        print(f"[{self.time_step:04d}] State={self.current_state:>14}  timer={self.state_timer:03d}  pos={eef_pos}")
        return action


    def _pid_pos(self, current_pos, target_pos, max_output_override=None):
        """
        [Short Description]: Compute position delta from PID; clip to max_output or override.
        
        Args:
            current_pos (np.ndarray): Current 3D position.
            target_pos (np.ndarray): Desired 3D position.
            max_output_override (float | None): Optional clip; uses max_output if None. max_output is the maximum output of the PID controller
        Returns:
            np.ndarray: 3D position delta.
        Notes:
            Updates pos_pid.target; uses instance dt.
        """
        cap = max_output_override if max_output_override is not None else self.max_output
        
        self.pos_pid.target = np.array(target_pos, dtype=np.float64)
        u = self.pos_pid.update(current_pos=np.array(current_pos, dtype=np.float64), dt=self.dt)
        
        return np.clip(u, -cap, cap)

    # pitch = angle of the end effector around the x-axis
    def _set_pitch_target(self, current_quat, pitch_degrees):
        """
        [Short Description]: Build target quat = (pitch rotation) * (base quat); base captured on first call.
        the idea is that we want to know the target quaternion for the end effector based on the current quaternion and the pitch angle
        
        Args:
            current_quat (np.ndarray): Current EEF quaternion; used to set base_quat_for_pitch if None.
            pitch_degrees (float): Pitch angle in degrees.
        Returns:
            np.ndarray: Target quaternion (x, y, z, w).
        Notes:
            None
        """
        if self.base_quat_for_pitch is None:
            self.base_quat_for_pitch = current_quat.copy()
        
        pitch_rad = np.radians(pitch_degrees)
        pitch_q = quat_from_euler(roll=0.0, pitch=pitch_rad, yaw=0.0)
        
        return quat_multiply(pitch_q, self.base_quat_for_pitch)

    def _quat_servo(self, current_quat, target_quat, rot_max_override=None):
        """
        [Short Description]: Proportional quaternion servo; output axis-angle rate clipped to rot_max (or override).
        [AI Declaration]: Generated using Cursor AI with the prompt: "help me write the quat_servo function for DoorPolicy 
        I want to know how much to rotate the end effector to get to the target quaternion 
        using the current quaternion and the target quaternion and the rot_max_override which is the maximum angular velocity of the end effector
        
        Args:
            current_quat (np.ndarray): Current EEF quaternion.
            target_quat (np.ndarray): Target quaternion.
            rot_max_override (float | None): Optional clip on |angular velocity|; uses rot_max_angular_vel if None.
        Returns:
            np.ndarray: 3D axis-angle rate (clipped meaning it is not greater than the maximum angular velocity). 
            Also sets self.rot_error_mag to error angle.
        
        Notes:
            error_quat = target * inv(current); w = stiffness * angle * axis, then clip.
        """
        cap = rot_max_override if rot_max_override is not None else self.rot_max_angular_vel
        cur_inv = quat_inverse(current_quat)
        q_err = quat_multiply(target_quat, cur_inv)
        axis, angle = quat_to_axis_angle(q_err)
        self.rot_error_mag = angle

        w = self.rot_stiffness * angle * axis
        return np.clip(w, -cap, cap)

    # State executors
    def _execute_move_to_side(self, eef_pos, handle_pos, action):
        """
        [Short Description]: Move EEF to side approach pose (handle + side_approach_offset); gripper open.

        Args:
            eef_pos (np.ndarray): Current end-effector position.
            handle_pos (np.ndarray): Handle position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            Caches last_target in waypoint_cache.
            the reason we are caching the last target is because we want to know the target position 
            for the end effector so that we can move the end effector to the target position
        """
        target_pos = handle_pos + self.config["side_approach_offset"]
        self.waypoint_cache["last_target"] = target_pos
        action[0:3] = self._pid_pos(eef_pos, target_pos)
        action[6] = self.config["gripper_open"]
        return action

    def _execute_descend(self, eef_pos, handle_pos, action):
        """
        [Short Description]: Descend to handle (handle + descent_offset); gripper open.

        Args:
            eef_pos (np.ndarray): Current end-effector position.
            handle_pos (np.ndarray): Handle position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            Caches last_target in waypoint_cache.
        """
        target_pos = handle_pos + self.config["descent_offset"]
        self.waypoint_cache["last_target"] = target_pos
        action[0:3] = self._pid_pos(eef_pos, target_pos)
        action[6] = self.config["gripper_open"]
        return action

    def _execute_engage(self, eef_pos, handle_pos, action):
        """
        [Short Description]: Move EEF to engage pose (handle + small Y offset); gripper open.
        
        Args:
            eef_pos (np.ndarray): Current end-effector position.
            handle_pos (np.ndarray): Handle position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            Caches last_target in waypoint_cache.
        """
        target_pos = handle_pos + np.array([0.0, -0.025, 0.0], dtype=np.float64)
        self.waypoint_cache["last_target"] = target_pos
        action[0:3] = self._pid_pos(eef_pos, target_pos)
        action[6] = self.config["gripper_open"]
        return action

    def _execute_secure_grip(self, obs, eef_pos, handle_pos, action):
        """
        [Short Description]: Hold position at engage pose and actuate gripper to closed until complete.
         
        Args:
            obs (dict): Environment observation (gripper state).
            eef_pos (np.ndarray): Current end-effector position.
            handle_pos (np.ndarray): Handle position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            Uses _gripper_actuate with target_closed=True.
        """
        target_pos = handle_pos + np.array([0.0, -0.025, 0.0], dtype=np.float64)
        action[0:3] = self._pid_pos(eef_pos, target_pos)

        gripper_cmd, _done = self._gripper_actuate(obs, target_closed=True)
        action[6] = gripper_cmd
        return action

    def _execute_press_rotate(self, obs, eef_pos, eef_quat, handle_pos, action):
        """
        [Short Description]: Press and rotate handle (position at handle+press_displacement, pitch -105°); gripper closed. 
        Uses reduced max_output and rot_max to reduce the angular velocity of the end effector
        to prevent the end effector from overshooting the target position and orientation
        
        Args:
            obs (dict): Environment observation (unused; for signature consistency).
            eef_pos (np.ndarray): Current end-effector position.
            eef_quat (np.ndarray): Current end-effector quaternion.
            handle_pos (np.ndarray): Handle position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            Caches last_target; uses press_rotate_max_output and press_rotate_rot_max.
        """
        target_pos = handle_pos + self.config["press_displacement"]
        self.waypoint_cache["last_target"] = target_pos
        mo = self.config["press_rotate_max_output"]
        action[0:3] = self._pid_pos(eef_pos, target_pos, max_output_override=mo)

        target_quat = self._set_pitch_target(eef_quat, -105.0)
        rm = self.config["press_rotate_rot_max"]
        action[3:6] = self._quat_servo(eef_quat, target_quat, rot_max_override=rm)

        action[6] = self.config["gripper_closed"]
        return action

    def _execute_prep_pull(self, eef_pos, action):
        """
        [Short Description]: Retract EEF along Y by prep_retraction from prep_start (cached on first call); gripper closed.
        move the end effector along the y-axis by the prep_retraction distance from the prep_start position
        and cache the prep_start position so that we can retract the end effector to the prep_start position
        prep_start is the position of the end effector when the prep_pull state is entered
        last_target is the target position for the end effector

        Args:
            eef_pos (np.ndarray): Current end-effector position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            prep_start stored in waypoint_cache; last_target updated each step.
        """
        if "prep_start" not in self.waypoint_cache:
            self.waypoint_cache["prep_start"] = eef_pos.copy()

        start_pos = self.waypoint_cache["prep_start"]
        target_pos = start_pos.copy()
        target_pos[1] += self.config["prep_retraction"]
        self.waypoint_cache["last_target"] = target_pos

        action[0:3] = self._pid_pos(eef_pos, target_pos)
        action[6] = self.config["gripper_closed"]
        return action

    def _execute_sweep(self, eef_pos, action):
        """
        [Short Description]: Track sweep waypoints (arc around pivot); when done, emit zeros and open gripper.
        [AI Declaration]: Generated using Cursor AI with the prompt: "help me write the function that 
        tracks the sweep waypoints and when done, emits zeros and opens the gripper. given that we have the sweep_waypoints"
        and the sweep_index which is the index of the current sweep waypoint. how this should work is that we should move the end effector to the next sweep waypoint
        and when we are at the last sweep waypoint, we should emit zeros and open the gripper"
        AI helped me with the logic of the function.
        Args:
            eef_pos (np.ndarray): Current end-effector position.
            action (np.ndarray): 7D action array; modified in place.
        Returns:
            np.ndarray: action (same reference).
        Notes:
            Initializes trajectory via _initialize_sweep_trajectory if needed. Done when at last waypoint or timeout; then _stopped_steps incremented.
        """
        if self.sweep_waypoints is None:
            self._initialize_sweep_trajectory(eef_pos)

        last_wp = self.sweep_waypoints[-1]
        at_last = np.linalg.norm(last_wp - eef_pos) < 0.04
        sweep_done = (self.sweep_index >= len(self.sweep_waypoints) - 1 and at_last) or (self.state_timer > 220)

        if sweep_done:
            self._stopped_steps = getattr(self, '_stopped_steps', 0) + 1
            action[:] = 0.0
            action[6] = self.config["gripper_open"]
            return action

        self._stopped_steps = 0
        if self.sweep_index < len(self.sweep_waypoints):
            target_pos = self.sweep_waypoints[self.sweep_index]
            if np.linalg.norm(target_pos - eef_pos) < 0.04:
                self.sweep_index += 1
        else:
            target_pos = self.sweep_waypoints[-1]

        action[0:3] = self._pid_pos(eef_pos, target_pos)
        action[6] = self.config["gripper_closed"]
        return action

    # Transitions
    def _check_state_transition(self, eef_pos, eef_quat, obs):
        """
        [Short Description]: Check convergence/timeout for current state; advance to next state if done. EXECUTE_SWEEP is the end.
        [AI Declaration]: Generated using Cursor AI with the prompt: "help me write the check_state_transition function for DoorPolicy
        the idea is that we want to know if the end effector has converged to the target position or if the state has timed out"
        AI helped me with the logic of the function.
        Args:
            eef_pos (np.ndarray): Current end-effector position.
            eef_quat (np.ndarray): Current end-effector quaternion.
            obs (dict): Environment observation (for gripper completion, etc).
        Returns:
            None
        Notes:
            PRESS_AND_ROTATE and PREP_PULL use hold counts and dedicated timeouts; global timeout disabled for those.
        """
        # EXECUTE_SWEEP is terminal: we never transition out, just stop (handled in _execute_sweep)
        if self.current_state == self.EXECUTE_SWEEP:
            return

        converged = False

        timeout = self.state_timer >= self.max_state_duration

        if self.current_state == self.PRESS_AND_ROTATE:
            timeout = False  # use only hold_done / press_rotate_timeout; ignore global timeout
        if self.current_state == self.PREP_PULL:
            timeout = False  # use only hold_done / prep_pull_timeout; don't transition to sweep too soon

        if self.current_state in [self.MOVE_TO_SIDE, self.DESCEND_TO_HANDLE, self.ENGAGE_HANDLE]:
            tgt = self.waypoint_cache.get("last_target", eef_pos)
            converged = (np.linalg.norm(tgt - eef_pos) < self.config["position_threshold"])

        elif self.current_state == self.SECURE_GRIP:
            converged = self._gripper_is_complete()

        elif self.current_state == self.PRESS_AND_ROTATE:
            tgt = self.waypoint_cache.get("last_target", eef_pos)
            pos_err = np.linalg.norm(tgt - eef_pos)
            rot_err = self.rot_error_mag
            pos_ok = pos_err < self.config["press_rotate_pos_tolerance"]
            rot_ok = rot_err < self.config["press_rotate_rot_tolerance"]
            if pos_ok and rot_ok:
                self._press_rotate_hold_count += 1
            else:
                self._press_rotate_hold_count = 0
            hold_done = self._press_rotate_hold_count >= self.config["press_rotate_hold_steps"]
            
            # Ready to pull only when fully press+rotate AND held; dedicated timeout as fallback
            to = self.state_timer >= self.config["press_rotate_timeout"]
            if to:
                print(f"  >> PRESS_AND_ROTATE timeout ({self.state_timer} steps), forcing transition")
            converged = hold_done or to

        elif self.current_state == self.PREP_PULL:
            tgt = self.waypoint_cache.get("last_target", eef_pos)
            pos_err = np.linalg.norm(tgt - eef_pos)
            pos_ok = pos_err < self.config["prep_pull_pos_tolerance"]
            if pos_ok:
                self._prep_pull_hold_count += 1
            else:
                self._prep_pull_hold_count = 0
            hold_done = self._prep_pull_hold_count >= self.config["prep_pull_hold_steps"]
            to = self.state_timer >= self.config["prep_pull_timeout"]
            if to:
                print(f"  >> PREP_PULL timeout ({self.state_timer} steps), forcing transition")
            converged = hold_done or to

        if converged or timeout:
            if timeout:
                print(f"  >> TIMEOUT in {self.current_state}, forcing transition")
            self._transition_to_next_state()

    def _transition_to_next_state(self):
        """
        [Short Description]: Advance FSM to next state in sequence; reset timers, PID, caches, sweep, and gripper FSM.

        Args:
            None
        Returns:
            None
        Notes:
            No-op if current state not in seq or at last state. Clears waypoint_cache; _gripper_reset unless next is SECURE_GRIP.
        """
        seq = [
            self.MOVE_TO_SIDE,
            self.DESCEND_TO_HANDLE,
            self.ENGAGE_HANDLE,
            self.SECURE_GRIP,
            self.PRESS_AND_ROTATE,
            self.PREP_PULL,
            self.EXECUTE_SWEEP,
        ]
        if self.current_state not in seq:
            return

        idx = seq.index(self.current_state)
        if idx >= len(seq) - 1:
            return

        next_state = seq[idx + 1]
        print(f"\n>>> TRANSITION: {self.current_state} -> {next_state}\n")

        self.current_state = next_state
        self.state_timer = 0
        self.state_entry_time = self.time_step

        # reset controllers/caches
        self.pos_pid.reset()  # resets integral + derivative memory
        self.base_quat_for_pitch = None
        self.rot_error_mag = np.inf

        # reset sweep trajectory
        self.sweep_waypoints = None
        self.sweep_index = 0
        self._stopped_steps = 0
        self._press_rotate_hold_count = 0
        self._prep_pull_hold_count = 0

        # clear waypoint cache
        self.waypoint_cache.clear()

        # reset gripper FSM after grip step
        if next_state != self.SECURE_GRIP:
            self._gripper_reset()

    # Sweep trajectory
    def _initialize_sweep_trajectory(self, start_pos):
        """
        [Short Description]: Build arc waypoints around pivot (start + sweep_radius in Y); fixed Z. Sets sweep_waypoints and sweep_index.
        [AI Declaration]: Generated using Cursor AI with the prompt: "
        help me write the function that builds the sweep waypoints and sets the sweep_waypoints and sweep_index"
        the idea is that we want to build the sweep waypoints around the pivot point
        and set the sweep_waypoints and sweep_index.
        the goal is to move the end effector along an arc trajectory around the pivot point which is the start_pos + sweep_radius in Y"
        
        without AI, this was really hard for me.
        Args:
            start_pos (np.ndarray): Start 3D position (typically EEF at prep-pull end).
        Returns:
            None
        Notes:
            Uses sweep_segments, sweep_angle_range, sweep_radius; smoothed progress in first 25% of arc.
        """

        self.pivot_point = start_pos + np.array([0.0, self.config["sweep_radius"], 0.0], dtype=np.float64)
        
        # the locked altitude is the z-coordinate of the start_pos
        self.locked_altitude = float(start_pos[2])

        # the number of segments is the number of waypoints we want to generate
        n = int(self.config["sweep_segments"])
        angle_range = np.radians(self.config["sweep_angle_range"])

        v = start_pos - self.pivot_point

        # the reason for arctan2 is to get the angle between the start_pos and the pivot_point 
        start_angle = np.arctan2(v[1], v[0])

        self.sweep_waypoints = []
        for i in range(n + 1):
            progress = i / n
            if progress < 0.25:
                smooth = (progress / 0.25) ** 1.8 * 0.25
            else:
                smooth = progress

            ang = start_angle + angle_range * smooth
            wp = self.pivot_point.copy()
            wp[0] += self.config["sweep_radius"] * np.cos(ang)
            wp[1] += self.config["sweep_radius"] * np.sin(ang)
            wp[2] = self.locked_altitude
            self.sweep_waypoints.append(wp)

        self.sweep_index = 0

    # Gripper FSM 
    def _gripper_actuate(self, obs, target_closed: bool):
        """
        [Short Description]: Run embedded gripper FSM (idle -> actuating -> complete); return command and done flag.

        Args:
            obs (dict): Environment observation (robot0_gripper_qpos, robot0_gripper_qvel).
            target_closed (bool): True to close, False to open.
        Returns:
            tuple: (cmd, done). cmd is 1.0 or -1.0; done True when goal reached, stable, or timeout.
        Notes:
            Completes on threshold, stability (low velocity + small position variance), or grip_max_actuation_frames.
        """
        cmd = 1.0 if target_closed else -1.0

        cur_pos = float(obs["robot0_gripper_qpos"][0])
        cur_vel = float(obs["robot0_gripper_qvel"][0])

        self.grip_position_history.append(cur_pos)
        self.grip_velocity_history.append(abs(cur_vel))

        if self.grip_state == "idle":
            self.grip_state = "actuating"
            self.grip_frames_active = 0
            self.grip_frames_stable = 0

        if self.grip_state == "actuating":
            self.grip_frames_active += 1

            # goal reached checks
            if target_closed and cur_pos <= self.grip_closed_threshold:
                self.grip_state = "complete"
                return cmd, True
            if (not target_closed) and cur_pos >= self.grip_open_threshold:
                self.grip_state = "complete"
                return cmd, True

            # stability stop check
            if len(self.grip_position_history) >= 3:
                last3 = list(self.grip_position_history)[-3:]
                pos_var = np.var(last3)
                vel_avg = np.mean(list(self.grip_velocity_history)) if len(self.grip_velocity_history) else 0.0
                stable = (pos_var < self.grip_position_change_threshold) and (vel_avg < self.grip_velocity_threshold)

                if stable:
                    self.grip_frames_stable += 1
                else:
                    self.grip_frames_stable = 0

                if self.grip_frames_stable >= self.grip_stability_frames_required:
                    self.grip_state = "complete"
                    return cmd, True

            # timeout
            if self.grip_frames_active >= self.grip_max_actuation_frames:
                self.grip_state = "complete"
                return cmd, True

        return cmd, False

    def _gripper_is_complete(self):
        """
        [Short Description]: Return True if grip state is in complete state.
        
        Args:
            None
        Returns:
            bool: True if grip_state == "complete".
        Notes:
            None
        """
        return self.grip_state == "complete"

    def _gripper_reset(self):
        """
        [Short Description]: Reset grip state to idle; clear related values.

        Args:
            None
        Returns:
            None
        Notes:
            None
        """
        self.grip_state = "idle"
        self.grip_frames_stable = 0
        self.grip_frames_active = 0
        self.grip_position_history.clear()
        self.grip_velocity_history.clear()
