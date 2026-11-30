"""Mock walking deploy: fake motors (mock_calib's SDK), fake IMU, a FIFO as /dev/input/js0, a pty as the terminal."""
import os, sys, struct, threading, time, json, math
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "none"]
exec(open(os.path.join(os.path.dirname(__file__), "mock_calib.py")).read().split("if MODE == \"record\":")[0])
fifo = str(WORK / "fake_js0")
if os.path.exists(fifo): os.remove(fifo)
os.mkfifo(fifo)
def js(value, etype, number): return struct.pack("IhBB", 0, value, etype, number)
def pad_script():
    w = os.open(fifo, os.O_WRONLY)          # blocks until the deploy opens it
    time.sleep(4.0); os.write(w, js(-32767, 2, 1)); print("\n>>> [pad] left stick up (forward)", flush=True)
    time.sleep(2.0); os.write(w, js(-32767, 2, 0)); print("\n>>> [pad] left stick also left (turn CCW)", flush=True)
    time.sleep(2.0); os.write(w, js(0, 2, 0)); os.write(w, js(0, 2, 1)); os.write(w, js(-32767, 2, 3)); print("\n>>> [pad] left stick released, right stick left (strafe left)", flush=True)
    time.sleep(2.0); os.write(w, js(0, 2, 3)); os.write(w, js(1, 1, 1)); os.write(w, js(0, 1, 1)); print("\n>>> [pad] right stick released, B (soft stop)", flush=True)
    time.sleep(7.0); os.write(w, js(1, 1, 0)); os.write(w, js(0, 1, 0)); print("\n>>> [pad] A (resume)", flush=True)
    time.sleep(4.0); os.write(w, js(1, 1, 1)); os.write(w, js(0, 1, 1)); print("\n>>> [pad] B (soft stop again)", flush=True)
    time.sleep(30)
threading.Thread(target=pad_script, daemon=True).start()
BUNDLE = os.environ["BUNDLE"]          # bundle directory (absolute or relative to the current directory)
meta = json.load(open(os.path.join(BUNDLE, "policy.meta.json")))
if meta.get("action_mode") == "residual": cfg.action_scale = 0.5   # like the robot config; the meta must win
class FakePolicy:
    def __call__(self, obs):
        import torch
        assert obs.shape[-1] == 31, obs.shape
        return torch.zeros((1, 10)) if os.environ.get("ZERO") else torch.full((1, 10), 0.05 * float(obs[0, -5]))
lg, w, f, p = rd.setup_logging(WORK / "logs")
dep = rd.Deployment(cfg, FakePolicy(), lg, w, f, policy_joint_order=meta["joint_order"],
                    keyframes_path=None,
                    max_target_step_deg=10.0, command_meta=meta["command"], gamepad_device=fifo,
                    reference_library=(Path(BUNDLE) / "gait_library.npz") if meta.get("action_mode") == "residual" else None)
if meta.get("action_mode") == "residual":
    import logging as _l; rd.load_and_verify_policy  # (action_scale override is done by load_and_verify_policy on the robot)
    cfg.action_scale = float(meta["action_scale"])
type_line("y", 0.5); type_line("y", 3.0); type_line("y", 30.0)
dep.startup_sequence(); dep.run()
import csv
rows = list(csv.DictReader(open(p)))
import walk_command as wc
if dep.ref_gait is not None:
    worst = 0.0
    names = [j.name for j in cfg.joints]
    for i in range(1, len(rows) - 1):
        r0 = rows[i]
        cmd = [float(r0[k]) for k in ("obs_command_vx", "obs_command_vy", "obs_command_wz")]
        ph = float(r0["motion_time"]) + 0.02 / dep.cmd_table.period_s(cmd)   # logged BEFORE the advance; the target uses the next phase
        ref = dep.ref_gait.joint_ref(cmd, ph)
        worst = max(worst, max(abs(math.degrees(ref[n]) - float(r0[f"target_deg_{n}"])) for n in names))
    print(f"RESIDUAL zero-policy: max |logged target - reference(cmd, phase)| = {worst:.3f} deg")
print("CSV columns ok:", "obs_command_vx" in rows[0], "last cmd cols", [rows[-1][k] for k in ("obs_command_vx", "obs_command_vy", "obs_command_wz")], "rows", len(rows))
