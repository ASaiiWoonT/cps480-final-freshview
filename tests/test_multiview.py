from src.multiview import fuse_predictions, ViewPrediction

#--------------------
#1 view = first captured angle
#2 view = first two captured angles
#3 view = all
#---------------------

def test_single_view_passthrough():
    v = [ViewPrediction("v1", {"apparently_fresh": 0.8, "visible_spoilage": 0.2})]
    out = fuse_predictions(v)
    assert out["fused"]["apparently_fresh"] == 0.8

def test_two_view_average():
    v = [ViewPrediction("v1", {"apparently_fresh": 0.8, "visible_spoilage": 0.2}),
         ViewPrediction("v2", {"apparently_fresh": 0.4, "visible_spoilage": 0.6})]
    out = fuse_predictions(v)
    assert round(out["fused"]["apparently_fresh"], 2) == 0.6

def test_missing_view_handled():
    v = [ViewPrediction("v1", {"apparently_fresh": 0.9, "visible_spoilage": 0.1}),
         ViewPrediction("v2", {})]
    out = fuse_predictions(v)
    assert out["n_views"] == 1