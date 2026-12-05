import math



def entropy(probs: dict) -> float:
    return -sum(p * math.log(p) for p in probs.values() if p > 0)

def view_disagreement(per_view: dict) -> float:
    """Max pairwise difference in P(visible_spoilage) across views."""
    spoiled_vals = [p["visible_spoilage"] for p in per_view.values()]
    return max(spoiled_vals) - min(spoiled_vals) if len(spoiled_vals) > 1 else 0.0

def assess(fused: dict, per_view: dict, max_prob_threshold: float, disagreement_threshold: float) -> dict:
    """
    Apply the supplied thresholds to the fused score and per-view disagreement.
    """
    max_prob = max(fused.values())
    disagreement = view_disagreement(per_view)
    ent = entropy(fused)

    # Equivalent scores can differ by a few floating-point ulps at a policy boundary.
    below_confidence = max_prob_threshold - max_prob > 1e-12
    above_disagreement = disagreement - disagreement_threshold > 1e-12
    if below_confidence or above_disagreement:
        decision = "uncertain"
        message = "Views disagree or confidence is low — consider uploading another photo."
    else:
        decision = ("apparently_fresh" if fused["apparently_fresh"] >= fused["visible_spoilage"]
                     else "visible_spoilage")
        message = None

    return {"decision": decision, "max_prob": max_prob, "entropy": ent,
            "disagreement": disagreement, "message": message}
