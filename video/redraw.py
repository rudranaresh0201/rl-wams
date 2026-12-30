"""redraw.py   Draws recorded tries again, sharp, from any camera, with a ring around the target bowl. Needs only mujoco and scene.mjb (the frozen scene, exported once on Kaggle)."""
import os, numpy as np; os.environ.setdefault("MUJOCO_GL", "egl"); import mujoco
TARGET = "akita_black_bowl_1_main"
def load(path): m = mujoco.MjModel.from_binary_path(path); return m, mujoco.MjData(m)
def free(look, az, el, dist): c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = look; c.azimuth, c.elevation, c.distance = az, el, dist; return c
def ring(scene, pos, color, r=.078, n=48, size=.0035, up=.052):
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
        if scene.ngeom >= scene.maxgeom: return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, size), pos + [r * np.cos(a), r * np.sin(a), up], np.eye(3).flatten(), np.array(color, np.float32)); scene.geoms[scene.ngeom].emission = .8; scene.ngeom += 1
def frames(m, s, d, cam, w=1920, h=1080, steps=None, mark=(1, .45, .05, 1), aa=4):
    m.body_pos[:], m.body_quat[:] = d["body_pos"], d["body_quat"]; m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480); m.vis.quality.offsamples = aa; m.vis.quality.shadowsize = 4096
    r = mujoco.Renderer(m, h, w, max_geom=4000); o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[1] = 1; o.sitegroup[:] = 0; S = d["states"]; b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TARGET); assert b >= 0
    for t in (steps if steps is not None else range(0, len(S), 2)):
        t = min(t, len(S) - 1); i = int(t); f = t - i; q = S[i, 1:1 + m.nq]; s.qpos[:] = q if f == 0 else (1 - f) * q + f * S[i + 1, 1:1 + m.nq]; mujoco.mj_forward(m, s); r.update_scene(s, cam, o)          # in between two recorded moments: blended, only for smooth playback
        if mark: ring(r.scene, s.xpos[b], mark)
        yield r.render()
    r.close()
