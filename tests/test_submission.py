from src.app_pipeline import combine_results


def result(spoiled):
    return {"status":"success", "produce_type":"banana",
            "condition_probabilities":{"apparently_fresh":1-spoiled, "visible_spoilage":spoiled}}


def test_duplicate_filenames_retain_disagreement():
    fused = combine_results(["photo.jpg", "photo.jpg"], [result(.01), result(.99)])
    assert fused["assessment"]["decision"] == "uncertain"
    assert fused["assessment"]["disagreement"] == .98
    assert fused["fused"]["n_views"] == 2


def test_partial_batch_keeps_success_and_requests_retake():
    fused = combine_results(["one", "two"], [result(.99), {"status":"no_produce_detected"}])
    assert fused["status"] == "error" and "assessment" not in fused
    assert fused["per_view"][0]["probs"]["visible_spoilage"] == .99
