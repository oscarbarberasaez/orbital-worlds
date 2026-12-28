"""The figures of a camera's lens and sensor (`SensorProfile`), which `orbital_worlds.sensor` takes
and exports: here without PyTorch, for `camera_presets` in the Python of an engine."""

import math
from dataclasses import dataclass, replace

__all__ = ["AutoExposure", "SensorProfile", "ideal", "navcam", "profile_of"]


@dataclass(frozen=True)
class AutoExposure:
    """The exposure's controller, a state per environment. After each frame the pixels that hold a
    signal are metered: their `percentile` is taken to `level` of the full scale. The step is `gain`
    of the error in stops, at most `max_up` or `max_down`. It rests while the error is under `start`
    stops, and once moving goes on to `stop`.

    Signal is what stands `contrast` times over the background, so that neither black space nor the
    Sun's veil over it counts: the background is the image's darkest quarter, or `floor_sigma` of
    the read noise if that is more. Where nothing stands out so (less than `min_lit` of the pixels)
    it is all that is over the noise; where that is nothing either, the exposure opens by `max_up`.

    An image with more than `burnt` of its signal saturated says nothing of how much: the exposure
    closes by `max_down`, and does not come back to where it burnt until the scene's brightness has
    changed by a stop (the blooming comes and goes with it: it would swing for ever).

    With a target's mask, `target_weight` is the target's share of the metering, whatever its size
    (1: the target alone): a bright limb does not put out a dim target."""

    exposure_min_s: float = 2e-5
    exposure_max_s: float = 0.1
    level: float = 0.5
    percentile: float = 0.9
    gain: float = 0.6
    max_up: float = 2.0
    max_down: float = 3.0
    start: float = 0.25
    stop: float = 0.08
    burnt: float = 0.1
    min_lit: float = 2e-4
    floor_sigma: float = 6.0
    contrast: float = 2.0
    target_weight: float = 0.9

    def __post_init__(self):
        if not 0 < self.exposure_min_s <= self.exposure_max_s:
            raise ValueError("AutoExposure: 0 < exposure_min_s <= exposure_max_s")
        if not (0 < self.gain <= 1 and 0 < self.level < 1 and 0 < self.percentile <= 1):
            raise ValueError("AutoExposure: gain, level and percentile in (0, 1]")
        if not 1 <= self.contrast < math.inf:
            raise ValueError("AutoExposure: contrast of 1 or more")
        if not self.exposure_max_s < math.inf:
            raise ValueError("AutoExposure: a finite exposure_max_s")
        for name in ("max_up", "max_down", "floor_sigma"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"AutoExposure: {name} of 0 or more")
        for name in ("burnt", "min_lit", "target_weight"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"AutoExposure: {name} from 0 to 1")
        if not 0 <= self.stop <= self.start:
            raise ValueError("AutoExposure: 0 <= stop <= start")


@dataclass(frozen=True)
class SensorProfile:
    """A lens and a sensor. `with_(...)` changes some of it: `profile.with_(psf=False)`."""

    name: str = "custom"
    mono: bool = True
    # the lens
    f_number: float = 5.6
    transmittance: float = 0.85
    psf_sigma_px: float = 0.5  # its own blur (the diffraction's is added)
    halo_sigma_px: float = 0.0  # a wider Gaussian of `halo_share` of the light (0: none)
    halo_share: float = 0.0
    pst: tuple = ((5.0, 1e-4), (20.0, 1e-5), (45.0, 1e-6), (90.0, 1e-8), (180.0, 1e-10))
    # the sensor
    pixel_um: float = 5.5
    qe: tuple = (0.45, 0.6, 0.5)  # in `sensor.BANDS_NM`'s bands
    full_well_e: float = 12000.0
    dark_e_s: float = 100.0
    read_e: float = 10.0
    prnu: float = 0.01  # the pixels' gains' standard deviation, of the mean
    dsnu: float = 0.1  # their dark currents', of `dark_e_s`
    bits: int = 12
    black_level_dn: float = 64.0
    e_per_dn: float | None = None  # None: the full well at the ADC's last code
    exposure_s: float = 1e-3  # fixed, or where the automatic one starts
    auto_exposure: AutoExposure | None = None
    # the stages
    motion_blur: bool = True
    psf: bool = True
    stray_light: bool = True
    dark: bool = True
    shot_noise: bool = True
    read_noise: bool = True
    fixed_pattern: bool = True
    saturate: bool = True
    blooming: str = "none"  # "column" (a CCD's bleeding), "isotropic" or "none"
    quantise: bool = True
    # how finely
    blur_samples: int = 16  # instants over the exposure (about as many as the pixels of smear)
    blur_reach_px: int = 32  # how far out of its edge a moving thing's smear is sure to be drawn
    bloom_steps: int = 8  # "isotropic": how far the charge goes, px

    def __post_init__(self):
        if self.blooming not in ("none", "column", "isotropic"):
            raise ValueError(f"blooming: none, column or isotropic, not {self.blooming!r}")
        positive = ("f_number", "transmittance", "pixel_um", "full_well_e", "exposure_s", "bits",
                    "blur_samples", "blur_reach_px")  # fmt: skip
        for name in positive:
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name}: positive, not {getattr(self, name)!r}")
        for name in ("psf_sigma_px", "halo_sigma_px", "dark_e_s", "read_e", "prnu", "dsnu",
                     "bloom_steps"):  # fmt: skip
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name}: 0 or more, not {getattr(self, name)!r}")
        for name in ("bits", "blur_samples", "blur_reach_px", "bloom_steps"):
            if getattr(self, name) != int(getattr(self, name)):
                raise ValueError(f"{name}: whole, not {getattr(self, name)!r}")
            object.__setattr__(self, name, int(getattr(self, name)))  # a JSON's 8.0 is 8
        if not 0 <= self.halo_share <= 1:
            raise ValueError(f"halo_share: from 0 to 1, not {self.halo_share!r}")
        if self.e_per_dn is not None and not self.e_per_dn > 0:
            raise ValueError(f"e_per_dn: positive or None, not {self.e_per_dn!r}")
        if len(self.qe) != 3 or not all(q >= 0 for q in self.qe) or not sum(self.qe) > 0:
            raise ValueError("qe: one for each of BANDS_NM, 0 or more, and not all 0")
        if not 0 <= self.black_level_dn < 2**self.bits - 1:
            raise ValueError("black_level_dn: under the ADC's last code")
        if not self.saturation_dn > self.black_level_dn:
            raise ValueError("read_e, e_per_dn: the full well reads no more than the black level")
        angles = [a for a, _ in self.pst]
        if len(angles) < 2 or angles != sorted(set(angles)) or min(t for _, t in self.pst) <= 0:
            raise ValueError("pst: (angle in deg, transmittance > 0) pairs, the angles rising")

    def with_(self, **changes):
        return replace(self, **changes)

    @property
    def gain_e_dn(self):
        """Electrons per DN."""
        if self.e_per_dn is not None:
            return float(self.e_per_dn)
        return self.full_well_e / (2**self.bits - 1 - self.black_level_dn)

    @property
    def saturation_dn(self):
        """From this DN on a pixel is saturated: a full well reads no less, with 5 sigma of read
        noise to spare. Without the full well (`saturate`) it is the ADC's last code, and infinity
        without the ADC's limits (`quantise`) either."""
        last = 2**self.bits - 1 if self.quantise else math.inf
        if not self.saturate:
            return float(last)
        read = self.read_e if self.read_noise else 0.0
        full = self.black_level_dn + (self.full_well_e - 5 * read) / self.gain_e_dn
        # (whole DN with the ADC; without it, the single precision's to spare)
        return float(min(last, math.floor(full)) if self.quantise else full * (1 - 1e-6))


def ideal(**changes):
    """A sensor without noise, blur, veil, saturation or steps: DN linear in the radiance."""
    off = dict.fromkeys(("motion_blur", "psf", "stray_light", "dark", "shot_noise", "read_noise",
                         "fixed_pattern", "saturate", "quantise"), False)  # fmt: skip
    return SensorProfile(**{"name": "ideal", **off, "black_level_dn": 0.0, **changes})


def navcam(mono=True, **changes):
    """A navigation camera with automatic exposure. Its figures are round values of the order of a
    5.5 um global shutter CMOS's behind an f/5.6 lens with a baffle, not a product's: replace them
    with the data sheet's and the measured stray light of the camera to simulate."""
    base = {"name": "navcam" if mono else "navcam-rgb", "mono": mono, "exposure_s": 2e-4,
            "auto_exposure": AutoExposure(), "blooming": "isotropic"}  # fmt: skip
    return SensorProfile(**{**base, **changes})


def profile_of(name="navcam", **changes):
    """A profile from what a JSON can say: "navcam", "navcam-rgb" or "ideal", and changes to it
    (`auto_exposure`: None, or changes to its own)."""
    makers = {"navcam": navcam, "navcam-rgb": lambda: navcam(False), "ideal": ideal}
    if name not in makers:
        raise ValueError(f"sensor profile {name!r}: one of {', '.join(makers)}")
    return changed(makers[name](), changes)


def changed(profile, changes):
    """`profile` with the `changes` of a JSON: lists for tuples, and `auto_exposure` None or changes
    to its own."""
    changes = dict(changes)
    if isinstance(changes.get("auto_exposure"), dict):
        base = profile.auto_exposure or AutoExposure()
        changes["auto_exposure"] = replace(base, **changes["auto_exposure"])
    if "pst" in changes:
        changes["pst"] = tuple(tuple(pair) for pair in changes["pst"])
    if "qe" in changes:
        changes["qe"] = tuple(changes["qe"])
    return profile.with_(**changes)
