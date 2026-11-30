import math

#max_prob_threshold and disagreement_threshold ARE PLACEHOLDERS

def entropy(probs: dict) -> float:
    return -sum(p * math.log(p + 1e-12) for p in probs.values() if p > 0)

def view_disagreement(per_view: dict) -> float:
    """Max pairwise difference in P(visible_spoilage) across views."""
    spoiled_vals = [p["visible_spoilage"] for p in per_view.values()]
    return max(spoiled_vals) - min(spoiled_vals) if len(spoiled_vals) > 1 else 0.0

def assess(fused: dict, per_view: dict, max_prob_threshold: float, disagreement_threshold: float) -> dict:
    """
    Thresholds must come from validation data (Day 5 task 5), not be invented here.
    """
    max_prob = max(fused.values())
    disagreement = view_disagreement(per_view)
    ent = entropy(fused)

    if max_prob < max_prob_threshold or disagreement > disagreement_threshold:
        decision = "uncertain"
        message = "Views disagree or confidence is low — consider uploading another photo."
    else:
        decision = ("apparently_fresh" if fused["apparently_fresh"] >= fused["visible_spoilage"]
                     else "visible_spoilage")
        message = None

    return {"decision": decision, "max_prob": max_prob, "entropy": ent,
            "disagreement": disagreement, "message": message}