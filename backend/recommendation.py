"""
Recommends an "estimated best" denoising method. Since there is no
ground-truth clean image, this is a weighted score over no-reference
signals, NOT an objectively verified best answer -- we're upfront about
that in the reasons returned to the frontend.
"""


def _normalize(value, values):
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return 0.5
    return (value - lo) / (hi - lo)


def recommend_best_method(evaluations):
    """
    evaluations: dict { method_name: metrics_dict } (see metrics.evaluate_method)
    Returns: (best_method_name, reasons: list[str])
    """
    if not evaluations:
        return None, []

    noise_vals = [m["noise_estimate"] for m in evaluations.values()]
    time_vals = [m["time_sec"] for m in evaluations.values()]
    brisque_vals = [m["brisque"] for m in evaluations.values() if m["brisque"] is not None]

    scores = {}
    for name, m in evaluations.items():
        noise_score = 1 - _normalize(m["noise_estimate"], noise_vals)  # less noise -> better
        time_score = 1 - _normalize(m["time_sec"], time_vals)          # faster -> better

        if m["brisque"] is not None and brisque_vals:
            quality_score = 1 - _normalize(m["brisque"], brisque_vals)  # lower brisque -> better
        else:
            quality_score = 0.5  # neutral if BRISQUE unavailable

        # Quality matters most, then noise reduction, then speed.
        total = 0.5 * quality_score + 0.3 * noise_score + 0.2 * time_score
        scores[name] = total

    best = max(scores, key=scores.get)
    m = evaluations[best]

    reasons = [f"Estimated remaining noise: {m['noise_estimate']}"]
    if m["brisque"] is not None:
        reasons.append(f"BRISQUE quality score: {m['brisque']} (lower is better)")
    reasons.append(f"Processing time: {m['time_sec']}s")
    reasons.append("Note: this is an estimated best result (no clean reference image was available).")

    return best, reasons
