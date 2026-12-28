import dataclasses
import json
import math
import subprocess
import sys

import numpy as np
import pytest

import orbital_worlds
from orbital_worlds import sensor as S
from orbital_worlds.camera_presets import (
    CAMERA_PRESETS,
    CameraPreset,
    camera_preset,
    sensor_request,
)
from orbital_worlds.frames import Camera
from orbital_worlds.sensor import AutoExposure, SensorProfile, ideal, navcam, profile_of

OBSERVERS = {"observer_1080p", "observer_wide_720p"}


def asked(spec):
    """The profile the server makes of a request that has gone through JSON."""
    spec = json.loads(json.dumps(spec))
    return profile_of(spec["profile"], **spec["changes"])


def test_the_catalogue_has_sensors_and_views_to_look_at():
    assert {n for n, p in CAMERA_PRESETS.items() if p.sensor is None} == OBSERVERS
    for name, preset in CAMERA_PRESETS.items():
        assert preset.name == name and camera_preset(name) == preset
    assert camera_preset("proximity_wide").sensor == navcam()
    assert camera_preset("proximity_wide_rgb").sensor == navcam(mono=False)
    assert camera_preset("ideal_linear").sensor == ideal()
    # a profile's name is not a preset's: `compose(sensor="navcam")` stays what it was
    assert not set(CAMERA_PRESETS) & {"navcam", "navcam-rgb", "ideal"}
    with pytest.raises(ValueError, match="observer_1080p"):
        camera_preset("nothing")


def test_changes_make_another_preset_and_leave_the_catalogues():
    before = dict(CAMERA_PRESETS)
    preset = camera_preset("proximity_wide", width=640.0, height=480, motion_blur=False,
                           exposure_s=1e-3, auto_exposure=None, qe=[0.3, 0.5, 0.4])  # fmt: skip
    assert (preset.width, preset.height, preset.hfov_deg) == (640, 480, 70.0)
    assert type(preset.width) is int
    assert preset.sensor == navcam(motion_blur=False, exposure_s=1e-3, auto_exposure=None,
                                   qe=(0.3, 0.5, 0.4))  # fmt: skip
    metered = camera_preset("navcam_narrow", auto_exposure={"level": 0.3}).sensor.auto_exposure
    assert metered == AutoExposure(min_lit=2.5e-6, level=0.3)
    assert camera_preset("navcam_narrow", sensor=None, name="far").sensor is None
    assert camera_preset("observer_1080p", sensor=navcam(), read_e=2.0).sensor.read_e == 2.0
    half = camera_preset("observer_1080p").scaled(0.5)
    assert (half.width, half.height, half.hfov_deg) == (960, 540, 50.0)
    assert dict(CAMERA_PRESETS) == before
    with pytest.raises(TypeError):
        CAMERA_PRESETS["mine"] = preset
    with pytest.raises(dataclasses.FrozenInstanceError):
        preset.width = 10
    K = preset.K
    K[0, 0] = 0
    assert preset.K[0, 0] > 0


def test_wrong_presets_are_refused():
    for wrong in ({"width": 0}, {"height": 10.5}, {"width": math.inf}, {"width": math.nan},
                  {"hfov_deg": 180}, {"hfov_deg": 0}, {"sensor": "navcam"}):  # fmt: skip
        with pytest.raises(ValueError, match=next(iter(wrong))):
            camera_preset("proximity_wide", **wrong)
    with pytest.raises(ValueError, match="no sensor to change: read_e"):
        camera_preset("observer_1080p", read_e=1.0)
    with pytest.raises(TypeError, match="zoom"):
        camera_preset("proximity_wide", zoom=2)


def test_the_camera_has_the_presets_image():
    preset = camera_preset("proximity_wide")
    position, target = np.array([7e6, 0, 0]), np.array([6.4e6, 1e5, 0])
    a = preset.looking_at(position, target)
    b = Camera.looking_at(position, target, 1280, 960, 70.0)
    c = preset.camera(position, b.rotation, frame="eci")
    for camera in (a, c):
        assert (camera.width, camera.height) == (1280, 960)
        assert np.array_equal(camera.K, b.K) and np.array_equal(camera.rotation, b.rotation)
    assert (a.frame, c.frame) == ("ecef", "eci")
    assert 2 * math.degrees(math.atan(640 / a.K[0, 0])) == pytest.approx(70.0)


def test_the_sensor_is_the_presets_and_an_observer_has_none():
    preset = camera_preset("proximity_wide_rgb", width=64, height=48)
    sensor = preset.make_sensor(2, device="cpu", backend="torch", seed=3)
    assert sensor.profile is preset.sensor and (sensor.num_envs, sensor.seed) == (2, 3)
    assert sensor.K.shape == (2, 3, 3) and np.allclose(sensor.K[1].numpy(), preset.K)
    assert camera_preset("observer_1080p").make_sensor(2, device="cpu") is None


@pytest.mark.parametrize("pixels", [3, 8, 15])
def test_the_narrow_cameras_exposure_settles_on_a_far_target(pixels):
    import torch

    preset = camera_preset("navcam_narrow")
    sensor = preset.make_sensor(device="cpu", backend="torch")
    x = torch.zeros(1, 3, preset.height, preset.width)
    x[:, :, 512, 512 : 512 + pixels] = torch.tensor(S.CameraModel().k)[None, :, None] * 0.3
    frames = [sensor.capture(x) for _ in range(20)]
    assert not any(f.saturated.any() for f in frames[10:])
    times = [float(f.exposure_s) for f in frames[10:]]
    assert max(times) < 1.2 * min(times)
    assert float((frames[-1].image - frames[-1].black_level_dn).max()) > 400


def test_a_request_carries_the_presets_sensor():
    for name, preset in CAMERA_PRESETS.items():
        for given in (name, preset, {"profile": name}, {"profile": preset, "omega_cam": [0, 1, 0]}):
            spec = sensor_request(given)
            if preset.sensor is None:
                assert spec is None
                continue
            assert asked(spec).with_(name=preset.sensor.name) == preset.sensor
            assert spec.get("omega_cam") == (given.get("omega_cam") if isinstance(given, dict)
                                             else None)  # fmt: skip
    changes = {"f_number": 2.8, "auto_exposure": {"level": 0.3}}
    given = {"profile": "navcam_narrow", "changes": changes, "seed": 7}
    spec = sensor_request(given)
    assert spec["seed"] == 7 and asked(spec).f_number == 2.8
    assert asked(spec).auto_exposure == AutoExposure(min_lit=2.5e-6, level=0.3)
    assert given == {"profile": "navcam_narrow", "changes": changes, "seed": 7}
    # what is not a preset goes as it is
    for same in (None, "navcam", "ideal", "nothing", {"profile": "navcam", "seed": 1},
                 {"changes": {"bits": 10}}):  # fmt: skip
        assert sensor_request(same) is same
    with pytest.raises(ValueError, match="no sensor to change"):
        sensor_request({"profile": "observer_1080p", "changes": {"bits": 10}})
    for name in ("observer_1080p", "proximity_wide"):
        with pytest.raises(ValueError, match="unknown.*omega"):
            sensor_request({"profile": name, "omega": [0, 1, 0]})
    with pytest.raises(TypeError, match="width"):  # the image is the request's
        sensor_request({"profile": "proximity_wide", "changes": {"width": 10}})


def test_the_names_before_are_the_same_objects():
    assert orbital_worlds.SensorProfile is SensorProfile is S.SensorProfile
    assert orbital_worlds.AutoExposure is AutoExposure
    assert orbital_worlds.CameraPreset is CameraPreset
    assert orbital_worlds.camera_preset is camera_preset
    assert orbital_worlds.CAMERA_PRESETS is CAMERA_PRESETS


def test_the_presets_and_the_client_do_not_need_pytorch():
    code = """
import sys
sys.modules["torch"] = None
import orbital_worlds.client
from orbital_worlds import SensorProfile, camera_preset
preset = camera_preset("proximity_wide", read_e=5.0)
print(preset.looking_at([7e6, 0, 0], [0, 0, 0]).width, preset.sensor.read_e)
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["1280", "5.0"]
