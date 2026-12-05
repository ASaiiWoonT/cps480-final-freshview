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


def test_file_pipeline_retains_other_views_after_an_inference_error(monkeypatch):
    from io import BytesIO
    from PIL import Image
    from src import app_pipeline

    outputs = iter([RuntimeError("model unavailable for this view"), result(.95)])

    def analyze(*args, **kwargs):
        output = next(outputs)
        if isinstance(output, Exception):
            raise output
        return output

    monkeypatch.setattr(app_pipeline, "analyze_image", analyze)
    photos = []
    for _ in range(2):
        stream = BytesIO()
        Image.new("RGB", (32, 32)).save(stream, format="PNG")
        stream.name = "same.png"
        photos.append(stream)
    combined = app_pipeline.run_multiview_pipeline(photos, models=(None, None))
    assert combined["error"] == "processing_failed"
    assert [v["status"] for v in combined["per_view"]] == ["processing_failed", "success"]


def test_cli_missing_file_reports_path_before_loading_models(tmp_path, monkeypatch, capsys):
    import sys
    import pytest
    from demo import run_demo

    path = tmp_path / "missing.jpg"
    monkeypatch.setattr(sys, "argv", ["run_demo.py", str(path)])
    monkeypatch.setattr(run_demo, "load_models", lambda device: pytest.fail("Missing input should stop the CLI"))
    with pytest.raises(SystemExit) as error:
        run_demo.main()
    assert error.value.code == 2
    assert str(path) in capsys.readouterr().err
