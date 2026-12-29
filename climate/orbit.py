"""Orbital geometry of Mars for arbitrary (past) orbital elements."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

SEMI_MAJOR_AU = 1.52366
SOL_SECONDS = 88775.244
YEAR_SOLS = 668.6
SOLAR_CONSTANT_1AU = 1361.0  # W m-2


def solar_declination(ls_deg: ArrayLike, obliquity_deg: float) -> NDArray[np.float64]:
    """Solar declination [rad] at solar longitude ``ls_deg``."""
    return np.arcsin(np.sin(np.radians(obliquity_deg)) * np.sin(np.radians(ls_deg)))


def cos_zenith(lat_rad: ArrayLike, dec_rad: ArrayLike, hour_angle_rad: ArrayLike) -> NDArray[np.float64]:
    """Cosine of the solar zenith angle, clipped at zero (sun below horizon)."""
    lat = np.asarray(lat_rad, dtype=float)
    mu = np.sin(lat) * np.sin(dec_rad) + np.cos(lat) * np.cos(dec_rad) * np.cos(hour_angle_rad)
    return np.clip(mu, 0.0, None)


@dataclass(frozen=True)
class Orbit:
    """Keplerian orbit of Mars with a given spin-axis obliquity.

    Attributes
    ----------
    obliquity : degrees
    eccentricity : dimensionless
    ls_perihelion : solar longitude of perihelion, degrees (present day ~251)
    """

    obliquity: float = 25.19
    eccentricity: float = 0.0934
    ls_perihelion: float = 251.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.obliquity <= 90.0:
            raise ValueError("obliquity must be within [0, 90] degrees")
        if not 0.0 <= self.eccentricity < 1.0:
            raise ValueError("eccentricity must be within [0, 1)")

    @property
    def year_seconds(self) -> float:
        return YEAR_SOLS * SOL_SECONDS

    def _mean_anomaly_at_ls0(self) -> float:
        e = self.eccentricity
        nu0 = np.radians(-self.ls_perihelion)
        ecc_anom = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu0 / 2.0))
        return float(ecc_anom - e * np.sin(ecc_anom))

    def ls_at(self, t_seconds: ArrayLike) -> NDArray[np.float64]:
        """Solar longitude [deg] at time ``t_seconds`` after northern spring equinox (Ls=0)."""
        e = self.eccentricity
        mean = 2.0 * np.pi * np.asarray(t_seconds, dtype=float) / self.year_seconds
        mean = mean + self._mean_anomaly_at_ls0()
        ecc = mean.copy()
        for _ in range(30):
            ecc = ecc - (ecc - e * np.sin(ecc) - mean) / (1.0 - e * np.cos(ecc))
        nu = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(ecc / 2), np.sqrt(1 - e) * np.cos(ecc / 2))
        return np.mod(np.degrees(nu) + self.ls_perihelion, 360.0)

    def distance_au(self, ls_deg: ArrayLike) -> NDArray[np.float64]:
        """Sun-Mars distance [AU] at solar longitude ``ls_deg``."""
        e = self.eccentricity
        nu = np.radians(np.asarray(ls_deg, dtype=float) - self.ls_perihelion)
        return SEMI_MAJOR_AU * (1 - e**2) / (1 + e * np.cos(nu))

    def solar_flux(self, ls_deg: ArrayLike) -> NDArray[np.float64]:
        """Top-of-atmosphere solar flux [W m-2] normal to the sun."""
        return SOLAR_CONSTANT_1AU / self.distance_au(ls_deg) ** 2
