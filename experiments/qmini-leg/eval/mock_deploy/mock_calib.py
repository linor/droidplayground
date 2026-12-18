"""Mock test of the absolute calibration: fake SDK whose rotor reports a single-turn angle.

    python3 mock_calib.py ../.. ../../robot_config_qmini_walk.json record|run

argv: the directory with robot_deploy.py, the robot config, the mode. Logs and the
fake gamepad FIFO go to $MOCK_DIR (default: a new temp dir). If the config's
stand_pose_reference file does not exist (it lives on the robot), a copy of the
config with a mock reference -- the fake motors' power-on pose -- is used instead.
The mock_walk_*.py scripts exec the part of this file above the record-mode branch."""
import os, sys, types, math, threading, time, pty, logging, json, tempfile
from pathlib import Path
sys.path.insert(0, sys.argv[1]); CFG = sys.argv[2]; MODE = sys.argv[3]
sdk = types.ModuleType("unitree_actuator_sdk")
G = 6.33
# "true" stand pose raw output angles (deg) like the real logs; hip roll has extra 3x gear
BASE = {(p, i): v for (p, i), v in {("/dev/ttyUSB3", 1): 7.67, ("/dev/ttyUSB3", 0): 6.40, ("/dev/ttyUSB2", 1): 7.83, ("/dev/ttyUSB2", 0): 15.87,
        ("/dev/ttyUSB1", 0): -7.03, ("/dev/ttyUSB1", 1): 5.85, ("/dev/ttyUSB1", 2): 55.94, ("/dev/ttyUSB0", 0): -8.98, ("/dev/ttyUSB0", 1): 50.77, ("/dev/ttyUSB0", 2): 5.78}.items()}
SHIFT = json.loads(os.environ.get("SHIFT", "{}"))      # {"port,id": deg} pose change vs reference
TURN = json.loads(os.environ.get("TURN", "{}"))        # {"port,id": +1} report one rotor turn higher
WORK = Path(os.environ.get("MOCK_DIR") or tempfile.mkdtemp(prefix="qmini_mock_"))
WORK.mkdir(parents=True, exist_ok=True)


def _mock_config(path):
    """The config unchanged if its stand reference exists, else a copy in WORK whose
    reference is the fake motors' power-on pose (raw output deg = BASE)."""
    raw = json.loads(Path(path).read_text())
    ref = raw.get("stand_pose_reference")
    if MODE == "record" or not ref or (Path(path).parent / ref).exists():
        return path
    (WORK / "stand_ref_mock.json").write_text(json.dumps({
        "recorded": "mock (fake motors' power-on pose)",
        "raw_deg": {j["name"]: BASE[(j["port"], j["motor_id"])] for j in raw["joints"]}}))
    raw["stand_pose_reference"] = "stand_ref_mock.json"
    out = WORK / Path(path).name
    out.write_text(json.dumps(raw, indent=1))
    print(f"[mock] {ref} not found next to the config -- using a mock stand reference ({out})", flush=True)
    return str(out)


CFG = _mock_config(CFG)
class MotorCmd:
    def __init__(self): self.kp = self.kd = self.q = self.dq = self.tau = 0.0; self.id = None; self.mode = None; self.motorType = None
class MotorData:
    def __init__(self): self.q = 0.0; self.dq = 0.0; self.tau = 0.0; self.temp = 30; self.merror = 0; self.motorType = None
STATE = {}
class SerialPort:
    def __init__(self, port): self.port = port
    def sendRecv(self, cmd, data):
        key = (self.port, cmd.id); k = f"{self.port},{cmd.id}"
        extra = 3.0 if self.port == "/dev/ttyUSB2" else 1.0
        inv = -1.0 if (self.port, cmd.id) in (("/dev/ttyUSB1", 0), ("/dev/ttyUSB0", 0)) else 1.0   # hip pitch inverted
        if key not in STATE:
            out = BASE[key] + SHIFT.get(k, 0.0) + TURN.get(k, 0) * 360.0 / (G * extra)
            STATE[key] = math.radians(out) * inv * G * extra
        if cmd.kp > 0: STATE[key] = cmd.q
        data.q = STATE[key]
sdk.MotorCmd, sdk.MotorData, sdk.SerialPort = MotorCmd, MotorData, SerialPort
sdk.MotorType = type("MT", (), {"GO_M8010_6": 0}); sdk.MotorMode = type("MM", (), {"FOC": 1})
sdk.queryMotorMode = lambda t, m: 1; sdk.queryGearRatio = lambda t: G
sys.modules["unitree_actuator_sdk"] = sdk
import imu_sensor
class FakeImu:
    def __init__(self, *a, **k): self.axis_remap = k.get("axis_remap"); self.last_diagnostics = None
    def read_robot_frame(self): return (0.0, 0.0, -1.0), (0.0, 0.0, 0.0)
    def reset_filter(self): pass
    def calibrate_gyro_bias(self, logger=None, **k):
        (logger.info if logger else print)("FakeImu: gyro bias calibration (mock: 0/0/0 deg/s)"); return [0.0, 0.0, 0.0]
imu_sensor.ImuSensor = FakeImu
import robot_deploy as rd
from pathlib import Path
master, slave = pty.openpty(); sys.stdin = os.fdopen(slave, "r")
def type_line(text, at):
    threading.Thread(target=lambda: (time.sleep(at), os.write(master, (text + "\n").encode())), daemon=True).start()
cfg = rd.RobotConfig.load(Path(CFG))
log = logging.getLogger("t"); log.addHandler(logging.StreamHandler(sys.stdout)); log.setLevel(logging.INFO)
if MODE == "record":
    type_line("y", 0.5); rd.record_stand_pose(cfg, log); print(open(cfg.stand_pose_reference).read()[-420:])
else:
    lg, w, f, p = rd.setup_logging(WORK / "logs")
    dep = rd.Deployment(cfg, None, lg, w, f, keyframes_path=Path(sys.argv[1]) / "keyframes_step_in_place_all_joints_2x_base_offset.json", open_loop_ref=True)
    type_line("n", 0.8)
    try: dep.startup_sequence()
    except SystemExit: pass
