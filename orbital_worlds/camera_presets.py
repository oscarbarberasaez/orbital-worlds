"""Cameras by name: an image's size and field of view, with the sensor of a real camera or without
one, for a view to look at. With NumPy alone (`CameraPreset.make_sensor` needs PyTorch).

    from orbital_worlds import camera_preset

    preset = camera_preset("proximity_wide", exposure_s=5e-4, auto_exposure=None)
    camera = preset.looking_at(position, target)     # a `Camera`
    sensor = preset.make_sensor(num_envs=64)         # a `Sensor`; None for an observer

- With a sensor, whose images are what it reads (`orbital_worlds.sensor`): `navcam_narrow`,
  `proximity_wide`, `proximity_wide_rgb` and `ideal_linear`.
- Without one (`sensor` None), pictures through the camera look (`EarthRenderer.to_srgb`):
  `observer_1080p` and `observer_wide_720p`.

The figures are round, representative ones of the usual order, not a product's nor a flown
camera's: replace them with the data sheet's and the calibration of the camera to simulate."""

import math
from dataclasses import asdict, dataclass, fields, replace
from types import MappingProxyType

from .frames import Camera, intrinsics
from .sensor_profile import AutoExposure, SensorProfile, changed, ideal, navcam

__all__ = ["CAMERA_PRESETS", "CameraPreset", "camera_preset", "sensor_request"]

# what the `sensor` of a server's "compose" may say (`server`'s docstring)
SENSOR_KEYS = frozenset({"profile", "changes", "seed", "omega_cam", "exposure_s", "sun_light",
                         "body_light", "target_mask"})  # fmt: skip


@dataclass(frozen=True)
class CameraPreset:
    """A camera without its pose: the image's size (px), its horizontal field of view (deg; square
    pixels) and its `sensor`, None for a view to look at."""

    name: str
    width: int
    height: int
    hfov_deg: float
    sensor: SensorProfile | None = None

    def __post_init__(self):
        for name in ("width", "height"):
            value = getattr(self, name)
            if not (0 < value < math.inf and value == int(value)):
                raise ValueError(f"{name}: whole and positive, not {value!r}")
            object.__setattr__(self, name, int(value))
        if not 0 < self.hfov_deg < 180:
            raise ValueError(f"hfov_deg: between 0 and 180, not {self.hfov_deg!r}")
        if not (self.sensor is None or isinstance(self.sensor, SensorProfile)):
            raise ValueError(f"sensor: a SensorProfile or None, not {self.sensor!r}")

    def with_(self, **changes):
        """Another preset with some of it changed: its own fields and, by their names, its
        sensor's (`SensorProfile`): `preset.with_(width=640, height=480, motion_blur=False)`.
        `name` is the preset's."""
        own = {k: changes.pop(k) for k in [f.name for f in fields(self)] if k in changes}
        preset = replace(self, **own)
        if not changes:
            return preset
        if preset.sensor is None:
            raise ValueError(f"{preset.name} has no sensor to change: {', '.join(changes)}")
        return replace(preset, sensor=changed(preset.sensor, changes))

    def scaled(self, factor):
        """The same view with `factor` times the pixels a side (rounded). The sensor's figures, its
        pixel's size among them, stay."""
        return replace(self, width=round(self.width * factor), height=round(self.height * factor))

    @property
    def K(self):
        """The intrinsics (3 x 3), a new array each time."""
        return intrinsics(self.width, self.height, self.hfov_deg)

    def camera(self, position, rotation, frame="ecef"):
        """The `Camera` at a pose (`Camera`'s own arguments)."""
        return Camera(position, rotation, self.K, self.width, self.height, frame)

    def looking_at(self, position, target, up=None, frame="ecef"):
        """The `Camera` at `position` looking at `target` (`Camera.looking_at`)."""
        return Camera.looking_at(position, target, self.width, self.height, self.hfov_deg, up=up,
                                 frame=frame)  # fmt: skip

    def make_sensor(self, num_envs=1, **options):
        """The `Sensor` of `num_envs` of these cameras, with `Sensor`'s `options` (device, k_rgb,
        seed...); None if the preset has none."""
        if self.sensor is None:
            return None
        from .sensor import Sensor

        return Sensor(self.sensor, num_envs, **{"K": self.K, **options})


# The focal lengths are those of navcam's 5.5 um pixels: 16 mm the narrow one, 5 mm the wide ones.
CAMERA_PRESETS = MappingProxyType({p.name: p for p in (
    # far range: a target of 3 pixels is enough for the automatic exposure (docs/sensor.md)
    CameraPreset("navcam_narrow", 1024, 1024, 20.0,
                 navcam(auto_exposure=AutoExposure(min_lit=2.5e-6))),
    CameraPreset("proximity_wide", 1280, 960, 70.0, navcam()),
    CameraPreset("proximity_wide_rgb", 1280, 960, 70.0, navcam(mono=False)),
    CameraPreset("ideal_linear", 1024, 1024, 40.0, ideal()),
    CameraPreset("observer_1080p", 1920, 1080, 50.0),
    CameraPreset("observer_wide_720p", 1280, 720, 80.0),
)})  # fmt: skip


def camera_preset(name, /, **overrides):
    """The preset of a name of `CAMERA_PRESETS`, with `overrides` (`CameraPreset.with_`)."""
    if name not in CAMERA_PRESETS:
        raise ValueError(f"camera preset {name!r}: one of {', '.join(CAMERA_PRESETS)}")
    return CAMERA_PRESETS[name].with_(**overrides)


def sensor_request(sensor):
    """The `sensor` of a server's "compose", its camera preset (a `CameraPreset` or a name, by
    itself or as the "profile") put as a profile and its changes, so that it goes through JSON; None
    for a preset without a sensor: a picture. Anything else as it is."""
    spec = dict(sensor) if isinstance(sensor, dict) else {"profile": sensor}
    preset = spec.get("profile")
    if isinstance(preset, str):
        preset = CAMERA_PRESETS.get(preset)
    if not isinstance(preset, CameraPreset):
        return sensor
    if set(spec) - SENSOR_KEYS:
        raise ValueError(f"sensor: unknown {sorted(set(spec) - SENSOR_KEYS)}")
    changes = spec.get("changes") or {}
    if preset.sensor is None:
        if changes:
            raise ValueError(f"{preset.name} has no sensor to change: {', '.join(changes)}")
        return None
    figures = asdict(changed(preset.sensor, changes))
    del figures["name"]  # (a label: `profile_of`'s own argument)
    return {**spec, "profile": "ideal", "changes": figures}
