"""Studentized, patient-level split conformal (M9-3, PROJECT_PLAN §4.3): the scores, each patient's
90%-rule score, the calibrated quantile, and one calibration/test split's coverage and width.
``diffusion.conformal`` runs them over its 1,000 splits."""

import math

import numpy as np

EPS = 1e-6

def studentized_scores(values, mean, std, eps = EPS):
    """s = |x - mu| / (sigma + eps) at every position, float64, same shape as values (N, T, D)."""
    np_values = np.asarray(values, dtype = np.float64)
    np_mean = np.asarray(mean, dtype = np.float64)
    np_std = np.asarray(std, dtype = np.float64)
    return np.abs(np_values - np_mean) / (np_std + eps)

def patient_scores(scores, target, rule = "quantile", level = 0.9):
    """One score per patient, shape (N,), from that patient's held-out scores (target == True).
    rule = "quantile": the ceil(level * m)-th smallest of the patient's m scores (the 90% rule).
    rule = "max": the largest. NaN for a patient with no held-out values."""
    if rule not in ["quantile", "max"]:
        raise ValueError(f"rule must be 'quantile' or 'max', not {rule!r}")
    target = np.asarray(target, dtype = bool)
    per_patient = []
    for patient, held in zip(scores, target):
        held_out = np.sort(patient[held])
        m = held_out.size
        if m == 0:
            per_patient.append(np.nan)
        elif rule == "quantile":
            per_patient.append(held_out[math.ceil(level * m) - 1])
        else:
            per_patient.append(held_out[-1])
    return np.array(per_patient, dtype = np.float64)

def conformal_quantile(cal_scores, alpha = 0.1):
    """The k-th smallest of the n scores, k = ceil((n + 1) * (1 - alpha)); inf if k > n."""
    np_scores = np.sort(np.asarray(cal_scores, dtype = np.float64))
    if np.isnan(np_scores).any():
        raise ValueError("cal_scores holds NaN: drop patients with no held-out values before calibrating")
    n = np_scores.size
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return np.inf
    return float(np_scores[k - 1])

def evaluate_split(patient_rule, patient_max, scores, std, target, groups, cal, test,
                   alpha = 0.1, eps = EPS, n_groups = 4):
    """One calibration/test split. cal, test: index arrays of patients (scored ones only).
    Returns a dict:
      qhat, qhat_max         - conformal_quantile of the cal patients' rule / max scores
      patient_coverage       - share of test patients with patient_rule <= qhat     (the guarantee)
      patient_coverage_max   - share of test patients with patient_max  <= qhat_max (reported beside)
      position_coverage      - share of the test patients' held-out values with s <= qhat (secondary)
      mean_width             - mean over those values of 2 * qhat * (std + eps)
      group_coverage         - list of n_groups: patient_coverage within each missingness group
                               (groups[i] in 0..n_groups-1); NaN for a group with no test patients
    eps must be the one scores were computed with, so that s <= qhat means inside mu +/- qhat * (std + eps)."""
    np_rule = np.asarray(patient_rule, dtype = np.float64)
    np_max = np.asarray(patient_max, dtype = np.float64)
    np_groups = np.asarray(groups)
    qhat = conformal_quantile(np_rule[cal], alpha)
    qhat_max = conformal_quantile(np_max[cal], alpha)

    covered = np_rule[test] <= qhat                               # one True/False per test patient
    held = np.asarray(target[test], dtype = bool)                 # their held-out values only
    test_scores = np.asarray(scores[test], dtype = np.float64)[held]
    test_std = np.asarray(std[test], dtype = np.float64)[held]
    test_groups = np_groups[test]
    group_coverage = [float(covered[test_groups == g].mean()) if (test_groups == g).any() else np.nan
                      for g in range(n_groups)]
    return {
        "qhat": qhat,
        "qhat_max": qhat_max,
        "patient_coverage": float(covered.mean()),
        "patient_coverage_max": float((np_max[test] <= qhat_max).mean()),
        "position_coverage": float((test_scores <= qhat).mean()),
        "mean_width": float((2 * qhat * (test_std + eps)).mean()),
        "group_coverage": group_coverage,
    }
