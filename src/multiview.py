from dataclasses import dataclass

@dataclass
class ViewPrediction:
    view_id: str
    probs: dict  # {"apparently_fresh": float, "visible_spoilage": float}

def fuse_predictions(views: list[ViewPrediction]) -> dict:
    """Average per-view probabilities. Handles 1, 2, or 3 views."""
    if not views:
        raise ValueError("No valid views provided")
    valid = [v for v in views if v.probs]
    if not valid:
        raise ValueError("All views invalid/missing")
    classes = valid[0].probs.keys()
    fused = {c: sum(v.probs[c] for v in valid) / len(valid) for c in classes}
    return {
        "fused": fused,
        "per_view": {v.view_id: v.probs for v in valid},
        "n_views": len(valid),
        "final_label": max(fused, key=fused.get),
    }