"""
Mamdani Fuzzy Inference System (FIS) for dynamic adaptation of PSO inertia weight (w)
and GA mutation probability (Pm) based on Swarm Diversity Index (SDI) and
Normalized Iteration Ratio (NIR).
"""

from __future__ import annotations

import numpy as np
try:
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    HAS_SKFUZZY = True
except ImportError:
    HAS_SKFUZZY = False


class MamdaniFuzzyController:
    """
    Mamdani Fuzzy Inference System implementing Table II and Figure 2 from the paper:
    Inputs:
        - SDI (Swarm Diversity Index) in [0, 1]: Low, Medium, High
        - NIR (Normalized Iteration Ratio) in [0, 1]: Early, Mid, Late
    Outputs:
        - w (Inertia Weight) in [0.2, 0.9]: Low (~0.25), Medium (~0.55), High (~0.85)
        - Pm (Mutation Probability) in [0.005, 0.20]: Low (~0.01), Medium (~0.08), High (~0.15)
    Defuzzification:
        - Centre of Gravity (Centroid)
    """

    def __init__(self):
        self._init_membership_parameters()
        self._build_skfuzzy_system()

    def _init_membership_parameters(self):
        """Define universe and trapezoidal/triangular MF parameters."""
        # Universes of discourse
        self.sdi_universe = np.linspace(0.0, 1.0, 201)
        self.nir_universe = np.linspace(0.0, 1.0, 201)
        self.w_universe = np.linspace(0.20, 0.90, 201)
        self.pm_universe = np.linspace(0.005, 0.20, 201)

        # SDI MFs: Low, Med, High
        self.sdi_mf = {
            "low": [0.0, 0.0, 0.20, 0.45],       # trapmf
            "med": [0.20, 0.50, 0.80],            # trimf
            "high": [0.55, 0.80, 1.0, 1.0],      # trapmf
        }

        # NIR MFs: Early, Mid, Late
        self.nir_mf = {
            "early": [0.0, 0.0, 0.20, 0.45],     # trapmf
            "mid": [0.20, 0.50, 0.80],            # trimf
            "late": [0.55, 0.80, 1.0, 1.0],      # trapmf
        }

        # Output w MFs: Low (0.25), Med (0.55), High (0.85)
        self.w_mf = {
            "low": [0.20, 0.20, 0.25, 0.42],     # centered near 0.25
            "med": [0.38, 0.55, 0.72],            # centered near 0.55
            "high": [0.68, 0.85, 0.90, 0.90],    # centered near 0.85
        }

        # Output Pm MFs: Low (0.01), Med (0.08), High (0.15)
        self.pm_mf = {
            "low": [0.005, 0.005, 0.01, 0.045],  # centered near 0.01
            "med": [0.035, 0.08, 0.125],         # centered near 0.08
            "high": [0.11, 0.15, 0.20, 0.20],    # centered near 0.15
        }

    def _build_skfuzzy_system(self):
        """Builds scikit-fuzzy ControlSystem if available."""
        if not HAS_SKFUZZY:
            return

        sdi = ctrl.Antecedent(self.sdi_universe, "sdi")
        nir = ctrl.Antecedent(self.nir_universe, "nir")
        w = ctrl.Consequent(self.w_universe, "w", defuzzify_method="centroid")
        pm = ctrl.Consequent(self.pm_universe, "pm", defuzzify_method="centroid")

        # Assign input MFs
        sdi["low"] = fuzz.trapmf(sdi.universe, self.sdi_mf["low"])
        sdi["med"] = fuzz.trimf(sdi.universe, self.sdi_mf["med"])
        sdi["high"] = fuzz.trapmf(sdi.universe, self.sdi_mf["high"])

        nir["early"] = fuzz.trapmf(nir.universe, self.nir_mf["early"])
        nir["mid"] = fuzz.trimf(nir.universe, self.nir_mf["mid"])
        nir["late"] = fuzz.trapmf(nir.universe, self.nir_mf["late"])

        # Assign output MFs
        w["low"] = fuzz.trapmf(w.universe, self.w_mf["low"])
        w["med"] = fuzz.trimf(w.universe, self.w_mf["med"])
        w["high"] = fuzz.trapmf(w.universe, self.w_mf["high"])

        pm["low"] = fuzz.trapmf(pm.universe, self.pm_mf["low"])
        pm["med"] = fuzz.trimf(pm.universe, self.pm_mf["med"])
        pm["high"] = fuzz.trapmf(pm.universe, self.pm_mf["high"])

        # The 9 Fuzzy Rules from Table II:
        rules = [
            # R1: Low SDI, Early NIR -> w High (0.85), Pm High (0.15)
            ctrl.Rule(sdi["low"] & nir["early"], (w["high"], pm["high"])),
            # R2: Low SDI, Mid NIR -> w Med (0.55), Pm High (0.15)
            ctrl.Rule(sdi["low"] & nir["mid"], (w["med"], pm["high"])),
            # R3: Low SDI, Late NIR -> w Low (0.25), Pm Med (0.08)
            ctrl.Rule(sdi["low"] & nir["late"], (w["low"], pm["med"])),
            # R4: Med SDI, Early NIR -> w High (0.85), Pm Med (0.08)
            ctrl.Rule(sdi["med"] & nir["early"], (w["high"], pm["med"])),
            # R5: Med SDI, Mid NIR -> w Med (0.55), Pm Med (0.08)
            ctrl.Rule(sdi["med"] & nir["mid"], (w["med"], pm["med"])),
            # R6: Med SDI, Late NIR -> w Low (0.25), Pm Low (0.01)
            ctrl.Rule(sdi["med"] & nir["late"], (w["low"], pm["low"])),
            # R7: High SDI, Early NIR -> w High (0.85), Pm Low (0.01)
            ctrl.Rule(sdi["high"] & nir["early"], (w["high"], pm["low"])),
            # R8: High SDI, Mid NIR -> w Med (0.55), Pm Low (0.01)
            ctrl.Rule(sdi["high"] & nir["mid"], (w["med"], pm["low"])),
            # R9: High SDI, Late NIR -> w Low (0.25), Pm Low (0.01)
            ctrl.Rule(sdi["high"] & nir["late"], (w["low"], pm["low"])),
        ]

        self.control_system = ctrl.ControlSystem(rules)
        self.simulation = ctrl.ControlSystemSimulation(self.control_system)

    def _trapmf_eval(self, x: float, abcd: list[float]) -> float:
        a, b, c, d = abcd
        if x <= a or x >= d:
            return 0.0
        elif a <= x <= b:
            return 1.0 if (b == a) else (x - a) / (b - a)
        elif b <= x <= c:
            return 1.0
        elif c <= x <= d:
            return 1.0 if (d == c) else (d - x) / (d - c)
        return 0.0

    def _trimf_eval(self, x: float, abc: list[float]) -> float:
        a, b, c = abc
        if x <= a or x >= c:
            return 0.0
        elif a <= x <= b:
            return 1.0 if (b == a) else (x - a) / (b - a)
        elif b <= x <= c:
            return 1.0 if (c == b) else (c - x) / (c - b)
        return 0.0

    def evaluate_direct(self, sdi_val: float, nir_val: float) -> tuple[float, float]:
        """
        Pure NumPy Mamdani centroid defuzzifier.
        Guarantees exact numerical determinism and immunity to edge-case singularities.
        """
        sdi_val = float(np.clip(sdi_val, 0.0, 1.0))
        nir_val = float(np.clip(nir_val, 0.0, 1.0))

        # Input membership degrees
        mu_sdi_low = self._trapmf_eval(sdi_val, self.sdi_mf["low"])
        mu_sdi_med = self._trimf_eval(sdi_val, self.sdi_mf["med"])
        mu_sdi_high = self._trapmf_eval(sdi_val, self.sdi_mf["high"])

        mu_nir_early = self._trapmf_eval(nir_val, self.nir_mf["early"])
        mu_nir_mid = self._trimf_eval(nir_val, self.nir_mf["mid"])
        mu_nir_late = self._trapmf_eval(nir_val, self.nir_mf["late"])

        # Rule firing strengths (min t-norm)
        # R1: Low & Early -> w High, Pm High
        r1 = min(mu_sdi_low, mu_nir_early)
        # R2: Low & Mid -> w Med, Pm High
        r2 = min(mu_sdi_low, mu_nir_mid)
        # R3: Low & Late -> w Low, Pm Med
        r3 = min(mu_sdi_low, mu_nir_late)
        # R4: Med & Early -> w High, Pm Med
        r4 = min(mu_sdi_med, mu_nir_early)
        # R5: Med & Mid -> w Med, Pm Med
        r5 = min(mu_sdi_med, mu_nir_mid)
        # R6: Med & Late -> w Low, Pm Low
        r6 = min(mu_sdi_med, mu_nir_late)
        # R7: High & Early -> w High, Pm Low
        r7 = min(mu_sdi_high, mu_nir_early)
        # R8: High & Mid -> w Med, Pm Low
        r8 = min(mu_sdi_high, mu_nir_mid)
        # R9: High & Late -> w Low, Pm Low
        r9 = min(mu_sdi_high, mu_nir_late)

        # Aggregate consequents using max s-norm
        act_w_high = max(r1, r4, r7)
        act_w_med = max(r2, r5, r8)
        act_w_low = max(r3, r6, r9)

        act_pm_high = max(r1, r2)
        act_pm_med = max(r3, r4, r5)
        act_pm_low = max(r6, r7, r8, r9)

        # Defuzzify w over w_universe
        w_u = self.w_universe
        w_low_curve = np.array([self._trapmf_eval(v, self.w_mf["low"]) for v in w_u])
        w_med_curve = np.array([self._trimf_eval(v, self.w_mf["med"]) for v in w_u])
        w_high_curve = np.array([self._trapmf_eval(v, self.w_mf["high"]) for v in w_u])

        agg_w = np.maximum.reduce([
            np.minimum(act_w_low, w_low_curve),
            np.minimum(act_w_med, w_med_curve),
            np.minimum(act_w_high, w_high_curve),
        ])

        sum_agg_w = np.sum(agg_w)
        if sum_agg_w > 1e-9:
            w_crisp = float(np.sum(w_u * agg_w) / sum_agg_w)
        else:
            w_crisp = 0.55

        # Defuzzify Pm over pm_universe
        pm_u = self.pm_universe
        pm_low_curve = np.array([self._trapmf_eval(v, self.pm_mf["low"]) for v in pm_u])
        pm_med_curve = np.array([self._trimf_eval(v, self.pm_mf["med"]) for v in pm_u])
        pm_high_curve = np.array([self._trapmf_eval(v, self.pm_mf["high"]) for v in pm_u])

        agg_pm = np.maximum.reduce([
            np.minimum(act_pm_low, pm_low_curve),
            np.minimum(act_pm_med, pm_med_curve),
            np.minimum(act_pm_high, pm_high_curve),
        ])

        sum_agg_pm = np.sum(agg_pm)
        if sum_agg_pm > 1e-9:
            pm_crisp = float(np.sum(pm_u * agg_pm) / sum_agg_pm)
        else:
            pm_crisp = 0.08

        return np.clip(w_crisp, 0.20, 0.90), np.clip(pm_crisp, 0.005, 0.20)

    def evaluate(self, sdi: float, nir: float) -> tuple[float, float]:
        """
        Evaluates FIS given SDI and NIR.
        Tries scikit-fuzzy simulation first, falling back smoothly to direct calculation.
        """
        sdi_clipped = float(np.clip(sdi, 0.0, 1.0))
        nir_clipped = float(np.clip(nir, 0.0, 1.0))

        if HAS_SKFUZZY and hasattr(self, "simulation"):
            try:
                self.simulation.input["sdi"] = sdi_clipped
                self.simulation.input["nir"] = nir_clipped
                self.simulation.compute()
                w_val = float(self.simulation.output["w"])
                pm_val = float(self.simulation.output["pm"])
                return float(np.clip(w_val, 0.20, 0.90)), float(np.clip(pm_val, 0.005, 0.20))
            except Exception:
                pass

        return self.evaluate_direct(sdi_clipped, nir_clipped)

    def generate_control_surface(self, resolution: int = 40) -> dict[str, np.ndarray]:
        """
        Computes 2D meshgrid surfaces for w(SDI, NIR) and Pm(SDI, NIR).
        """
        sdi_vals = np.linspace(0.0, 1.0, resolution)
        nir_vals = np.linspace(0.0, 1.0, resolution)
        S, N = np.meshgrid(sdi_vals, nir_vals)
        W = np.zeros_like(S)
        PM = np.zeros_like(S)

        for i in range(resolution):
            for j in range(resolution):
                w_val, pm_val = self.evaluate_direct(S[i, j], N[i, j])
                W[i, j] = w_val
                PM[i, j] = pm_val

        return {"sdi_grid": S, "nir_grid": N, "w_surface": W, "pm_surface": PM}


def calculate_sdi(positions: np.ndarray, lower_bounds: np.ndarray, upper_bounds: np.ndarray) -> float:
    """
    Computes Swarm Diversity Index (SDI):
    SDI(t) = (1 / (P * d)) * sum_i sum_j |x_ij - mean_j| / (x_max_j - x_min_j)
    Normalized to [0, 1].
    """
    P, d = positions.shape
    assert P > 0 and d > 0, "Swarm must have positive particles and dimensions"
    mean_j = np.mean(positions, axis=0)
    ranges = upper_bounds - lower_bounds
    # Prevent divide by zero if bounds are degenerate
    ranges = np.where(ranges <= 1e-12, 1.0, ranges)

    diff = np.abs(positions - mean_j) / ranges
    sdi = np.sum(diff) / (P * d)
    return float(np.clip(sdi, 0.0, 1.0))
