"""Measured energy: power sampling and the calibration of device power from profiling runs."""
import itertools

from toy import device, system
from heterollm.explorer import ProfileDB
from heterollm.power import PowerMeter


def test_power_meter_averages_samples_while_the_work_runs():
    gpu = itertools.cycle([100.0, 300.0])
    calls = []
    meter = PowerMeter({"dense": lambda: next(gpu), "df": lambda: 25.0}, {"dense": 0.001, "df": 0.001})
    n, elapsed, avg = meter.measure(lambda: calls.append(1), 0.05)
    assert n == len(calls) and n > 0 and elapsed >= 0.05
    assert abs(avg["dense"] - 200.0) <= 100.0 / 2  # alternating samples
    assert avg["df"] == 25.0


def test_device_power_is_calibrated_from_busy_fractions():
    # GPU idles at 40 W; busy half of a call it averages 140 W -> 240 W when active.
    db = ProfileDB.from_file_data({"measurements": [], "energy": [
        {"forward_s": 1e-3, "busy_s": {"dense": 0.5e-3, "df": 0.0}, "power_w": {"dense": 140.0, "df": 20.0},
         "idle_w": {"dense": 40.0, "df": 20.0}},
        {"forward_s": 2e-3, "busy_s": {"dense": 2e-3}, "power_w": {"dense": 240.0}, "idle_w": {"dense": 40.0}},
    ]})
    assert db.measured_power() == {"dense": (240.0, 40.0)}  # df never busy: no active estimate
    s = db.calibrate_power(system(device("gpu", "dense", 1e13, 1e12, power_active_w=300.0, power_idle_w=50.0),
                                  device("fpga", "df", 1e12, 4e11, power_active_w=25.0)))
    assert (s.device("dense").power_active_w, s.device("dense").power_idle_w) == (240.0, 40.0)
    assert s.device("df").power_active_w == 25.0
