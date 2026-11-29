"""UR12e forward/differential kinematics for the published Reality Check cell."""

import math

import mujoco
import numpy as np

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
TABLE = -0.187
UP = np.array([0.0, 0.0, 1.0])
LOWER = np.radians([-257.5, -350, -159.5, -350, -350, -350])
UPPER = np.radians([-78.5, 350, -30.5, 350, 350, 350])

# Joint chain from the participant bundle's UR12e model (engine assets/ur12e),
# using geom-free bodies, with the gripperframe offset from embodiment.py.
_XML = """
<mujoco>
  <compiler angle="radian"/>
  <default><joint type="hinge" axis="0 0 1"/><geom type="sphere" size=".001"/></default>
  <worldbody>
    <body quat="0 0 0 1">
      <body name="shoulder" pos="0 0 .1807"><joint/><geom/>
        <body name="upper" quat=".707107 .707107 0 0"><joint/><geom/>
          <body name="elbow" pos="-.6127 0 0"><joint/><geom/>
            <body name="wrist1" pos="-.57155 0 .17415"><joint/><geom/>
              <body name="wrist2" pos="0 -.11985 0" quat=".707107 .707107 0 0"><joint/><geom/>
                <body name="wrist3" pos="0 .11655 0" quat=".707107 -.707107 0 0"><joint/><geom/>
                  <body quat=".5 -.5 -.5 -.5">
                    <body name="flange" quat=".5 .5 .5 .5">
                      <site name="palm" pos="0 0 .1314" quat=".8314696123 0 0 .5555702330"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def unit(vector):
    vec = np.asarray(vector, dtype=float)
    return vec / max(np.linalg.norm(vec), 1e-9)


def frame(approach, closing):
    z = unit(approach)
    x = unit(np.cross(closing, z))
    return np.column_stack((x, np.cross(z, x), z))


def axis_rotation(axis, angle):
    axis = unit(axis)
    q = np.r_[math.cos(angle / 2), axis * math.sin(angle / 2)]
    return quat_rotation(q)


def quat_rotation(quat):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, np.asarray(quat, dtype=float))
    return result.reshape(3, 3)


def rotation_quat(matrix):
    result = np.empty(4)
    mujoco.mju_mat2Quat(result, np.ascontiguousarray(matrix).reshape(9))
    return result


def blend_rotation(a, b, amount):
    qa, qb = rotation_quat(a), rotation_quat(b)
    dot = float(qa @ qb)
    if dot < 0:
        qb = -qb
        dot = -dot
    if dot > .9995:
        return quat_rotation(unit(qa * (1 - amount) + qb * amount))
    angle = math.acos(np.clip(dot, -1, 1))
    return quat_rotation((math.sin((1 - amount) * angle) * qa + math.sin(amount * angle) * qb) / math.sin(angle))


def rotation_error(target, actual):
    quat = rotation_quat(target @ actual.T)
    xyz = quat[1:] * (1 if quat[0] >= 0 else -1)
    length = float(np.linalg.norm(xyz))
    return xyz * (2 * math.atan2(length, abs(quat[0])) / max(length, 1e-9))


class Arm:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(_XML)
        self.data = mujoco.MjData(self.model)
        self.palm = self.model.site("palm").id
        self.flange = self.model.body("flange").id
        self.jpos = np.empty((3, 6))
        self.jrot = np.empty((3, 6))
        self.jflange = np.empty((3, 6))
        self.parents = [self.model.body(n).id for n in ("shoulder", "upper", "elbow", "wrist1", "wrist2", "wrist3", "flange")]
        self.eye = np.eye(6)

    def pose(self, q):
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.palm].copy(), self.data.site_xmat[self.palm].reshape(3, 3).copy()

    def clearance(self, q):
        self.pose(q)
        pts = self.data.xpos[self.parents]
        return min(
            np.min(pts[:, 2]) + .20, np.min(pts[:, 0]) + .50, .95 - np.max(pts[:, 0]),
            np.min(pts[:, 1]) + .60, .45 - np.max(pts[:, 1]),
            self.data.xpos[self.parents[3], 2] - (TABLE + .055),
            self.data.xpos[self.parents[4], 2] - (TABLE + .052),
        )

    def camera_clearance(self):
        # Camera housing center and half-extent in the palm frame. The
        # bracket sits on -X of the palm and rotates with wrist 3.
        rotation = self.data.site_xmat[self.palm].reshape(3, 3)
        where = self.data.site_xpos[self.palm]
        center_z = float(where[2] + rotation[2] @ [-.1162, .00027, -.089])
        extent = float(np.abs(rotation[2]) @ [.029, .04475, .024])
        return center_z - extent - TABLE

    def solve(self, pos, rot, seed, iterations=22):
        q = seed.copy()
        for _ in range(iterations):
            where, orient = self.pose(q)
            move = pos - where
            turn = rotation_error(rot, orient)
            if np.linalg.norm(move) < .00015 and np.linalg.norm(turn) < .0006:
                break
            mujoco.mj_jacSite(self.model, self.data, self.jpos, self.jrot, self.palm)
            jac = np.vstack((self.jpos, .4 * self.jrot))
            change = jac.T @ np.linalg.solve(jac @ jac.T + .00005 * self.eye, np.r_[move, .4 * turn])
            change *= min(1, .25 / max(np.max(np.abs(change)), 1e-9))
            updated = np.clip(q + change, LOWER, UPPER)
            if np.max(np.abs(updated - q)) < 1e-7:
                break
            q = updated
        return q, float(np.linalg.norm(move) + .3 * np.linalg.norm(turn))

    def limit_delta(self, q, delta, previous, speed_limit=.41, acceleration=.018):
        delta = delta.copy()
        scale = min(1., .0495 / max(np.max(np.abs(delta)), 1e-9))
        delta *= scale
        change = delta - previous
        if np.linalg.norm(delta) > np.linalg.norm(previous):
            delta = previous + change * min(1., acceleration / max(np.max(np.abs(change)), 1e-9))
        self.pose(q + .5 * delta)
        mujoco.mj_jacBody(self.model, self.data, self.jflange, None, self.flange)
        speed = np.linalg.norm(self.jflange @ delta) / .05
        return delta * min(1., speed_limit / max(speed, 1e-9))



