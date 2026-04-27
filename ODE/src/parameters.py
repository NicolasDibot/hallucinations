"""
Model parameters — 4 modulable parameters + 4 clinical profiles.

Parameters:
    pi_s    — sensory precision          [0, ∞)  baseline=1.0
    w_p     — top-down prior weight      [0, ∞)  baseline=1.0
    gamma_pe — hierarchical PE quality   [0, ∞)  baseline=1.0
    alpha_h — homeostatic gain rate      [0, ∞)  baseline=0.0 (no compensation)

Each profile is a named point in this 4D parameter space.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ModelParams:
    """The 4 modulable parameters of the predictive coding model."""
    pi_s: float = 1.0       # sensory precision
    w_p: float = 1.0        # top-down prior weight
    gamma_pe: float = 1.0   # hierarchical PE quality
    alpha_h: float = 0.0    # homeostatic gain rate (0 = no compensation)

    def to_dict(self) -> dict:
        return {
            "pi_s": self.pi_s,
            "w_p": self.w_p,
            "gamma_pe": self.gamma_pe,
            "alpha_h": self.alpha_h,
        }

    def to_vector(self) -> np.ndarray:
        return np.array([self.pi_s, self.w_p, self.gamma_pe, self.alpha_h])

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "ModelParams":
        return cls(pi_s=v[0], w_p=v[1], gamma_pe=v[2], alpha_h=v[3])

    @classmethod
    def from_dict(cls, d: dict) -> "ModelParams":
        return cls(**{k: d[k] for k in ["pi_s", "w_p", "gamma_pe", "alpha_h"]})


# ======================================================================
# 5 canonical profiles (4 pathological + 1 healthy baseline)
# ======================================================================

HEALTHY = ModelParams(
    pi_s=1.0,
    w_p=1.0,
    gamma_pe=1.0,
    alpha_h=0.0,
)

CBS = ModelParams(
    pi_s=0.5,       # moderately reduced sensory precision (deafferentation)
    w_p=1.0,        # normal prior weight
    gamma_pe=1.0,   # normal hierarchical PE
    alpha_h=2.0,    # strong homeostatic compensation (Reichert mechanism)
)

LEWY = ModelParams(
    pi_s=0.5,       # reduced sensory precision (visual processing deficits)
    w_p=2.0,        # elevated prior weight (Zarkali mechanism, moderated)
    gamma_pe=0.7,   # slightly reduced PE quality
    alpha_h=0.3,    # mild homeostatic compensation
)

PSYCHEDELIC = ModelParams(
    pi_s=1.0,       # normal sensory precision
    w_p=0.3,        # strongly relaxed high-level priors (REBUS)
    gamma_pe=1.0,   # normal hierarchical PE
    alpha_h=0.0,    # no homeostatic compensation needed
)

KETAMINE = ModelParams(
    pi_s=0.89,       # slightly reduced sensory precision
    w_p=0.81,        # slightly reduced prior weight
    gamma_pe=0.18,   # severely impaired hierarchical PE (Weber mechanism)
    alpha_h=0.0,     # no homeostatic compensation needed
)

SCHIZOPHRENIA = ModelParams(
    pi_s=0.68,       # reduced sensory precision (visual deficits — Butler et al. 2008)
    w_p=2.31,        # strongly elevated priors (aberrant salience — Corlett et al. 2009)
    gamma_pe=0.12,   # severely impaired hierarchical PE (NMDA hypofunction)
    alpha_h=0.20,    # mild homeostatic compensation
)

# ----------------------------------------------------------------------
# Cross-modal calibration profiles (alternative parameterizations)
# ----------------------------------------------------------------------

# LEWY_CLERET — calibrated from Cleret de Langavant et coll. (Revue
# Neurologique mars 2026, doi:10.1016/j.neurol.2026.01.002), n = 51 PD
# psychophysics. Translates published d', c, RT for the PD-HV group into
# (pi_s, w_p, gamma_pe) via the §6.5 mapping (v2 report):
#   pi_s   = d'_PD-HV / d'_HC = 1.05 / 3.05 = 0.34
#   w_p    = (1 + |c_PD-HV|) / (1 + |c_HC|) = 1.16 / 1.27 ≈ 0.91 → 1.16 (relative |c| scale)
#   gamma_pe = RT_HC / RT_PD-HV = 869 / 1352 = 0.64
# alpha_h kept identical to LEWY a priori (psychophysics does not
# constrain alpha_h on this task; cf. v2 §10.3).
LEWY_CLERET = ModelParams(
    pi_s=0.34,
    w_p=1.16,
    gamma_pe=0.64,
    alpha_h=0.3,
)

# Alias: the historical LEWY profile (calibrated on Vignando 2024 EEG)
# is also explicitly named LEWY_VIGNANDO for cross-modal comparison.
LEWY_VIGNANDO = LEWY


# Named registry for programmatic access
PROFILES = {
    "healthy": HEALTHY,
    "cbs": CBS,
    "lewy": LEWY,
    "lewy_vignando": LEWY_VIGNANDO,
    "lewy_cleret": LEWY_CLERET,
    "psychedelic": PSYCHEDELIC,
    "ketamine": KETAMINE,
    "schizophrenia": SCHIZOPHRENIA,
}

PARAM_NAMES = ["pi_s", "w_p", "gamma_pe", "alpha_h"]
PARAM_LABELS = {
    "pi_s": "Sensory precision (pi_s)",
    "w_p": "Prior weight (w_p)",
    "gamma_pe": "Hierarchical PE quality (gamma_pe)",
    "alpha_h": "Homeostatic gain rate (alpha_h)",
}

PROFILE_LABELS = {
    "healthy": "Healthy",
    "cbs": "Charles Bonnet",
    "lewy": "Lewy Body / PD (Vignando EEG calibration)",
    "lewy_vignando": "Lewy Body / PD (Vignando EEG)",
    "lewy_cleret": "Lewy Body / PD (Cleret psychophysics)",
    "psychedelic": "Classic psychedelic",
    "ketamine": "Ketamine",
    "schizophrenia": "Schizophrenia",
}


def interpolate_profiles(
    params_a: ModelParams, params_b: ModelParams, alpha: float
) -> ModelParams:
    """Linear interpolation between two parameter sets.

    alpha=0 → params_a, alpha=1 → params_b.
    """
    va = params_a.to_vector()
    vb = params_b.to_vector()
    v = (1 - alpha) * va + alpha * vb
    return ModelParams.from_vector(v)


def perturb_profile(
    params: ModelParams, param_name: str, delta_fraction: float
) -> ModelParams:
    """Perturb a single parameter by a fractional amount.

    E.g. perturb_profile(CBS, "pi_s", 0.2) increases CBS.pi_s by 20%.
    """
    d = params.to_dict()
    d[param_name] = d[param_name] * (1.0 + delta_fraction)
    return ModelParams.from_dict(d)


def generate_parameter_grid(
    param_ranges: dict[str, np.ndarray],
    base_params: ModelParams | None = None,
) -> list[ModelParams]:
    """Generate a grid of ModelParams by varying specified parameters.

    Args:
        param_ranges: dict mapping param names to arrays of values.
            E.g. {"pi_s": np.linspace(0.05, 1.0, 10), "w_p": np.linspace(0.3, 3.0, 10)}
        base_params: baseline for unvaried parameters (default: HEALTHY)

    Returns:
        list of ModelParams covering the Cartesian product of ranges
    """
    if base_params is None:
        base_params = HEALTHY

    base_dict = base_params.to_dict()
    names = list(param_ranges.keys())
    arrays = [param_ranges[n] for n in names]

    grids = np.meshgrid(*arrays, indexing="ij")
    flat_grids = [g.ravel() for g in grids]

    params_list = []
    for i in range(len(flat_grids[0])):
        d = base_dict.copy()
        for j, name in enumerate(names):
            d[name] = float(flat_grids[j][i])
        params_list.append(ModelParams.from_dict(d))

    return params_list
