from src.uncertainty import assess

#max_prob_threshold and disagreement_threshold ARE PLACEHOLDERS
#these will be chosen from validation data from Team member 1's classifier

def test_agreement_confident():
    fused = {"apparently_fresh": 0.9, "visible_spoilage": 0.1}
    per_view = {"v1": {"apparently_fresh": 0.88, "visible_spoilage": 0.12},
                "v2": {"apparently_fresh": 0.92, "visible_spoilage": 0.08}}
    out = assess(fused, per_view, max_prob_threshold=0.7, disagreement_threshold=0.3)
    assert out["decision"] == "apparently_fresh"

def test_disagreement_triggers_uncertainty():
    fused = {"apparently_fresh": 0.5, "visible_spoilage": 0.5}
    per_view = {"v1": {"apparently_fresh": 0.9, "visible_spoilage": 0.1},
                "v2": {"apparently_fresh": 0.1, "visible_spoilage": 0.9}}
    out = assess(fused, per_view, max_prob_threshold=0.7, disagreement_threshold=0.3)
    assert out["decision"] == "uncertain"