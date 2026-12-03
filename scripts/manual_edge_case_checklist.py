"""
scripts/manual_edge_case_checklist.py — prints the test matrix to work through by hand
against the running Streamlit app. Not automated (UI testing), but ensures nothing is
skipped under time pressure.
"""
CASES = [
    ("No file uploaded, click Analyze", "Should show a clear message, not crash"),
    ("1 valid image", "Full result shown, no per-view disagreement possible (n=1)"),
    ("2 valid images, same item", "Fused result + per-view breakdown shown"),
    ("3 valid images, same item", "Fused result + per-view breakdown shown"),
    ("Non-image file (e.g. .txt renamed to .jpg)", "Clean 'invalid image' message"),
    ("Extremely large image (>20MB)", "Either processes or fails cleanly, no freeze"),
    ("Blank/corrupt image file", "Clean 'invalid image' message"),
    ("3 images of clearly different items", "Mismatched produce type error shown"),
    ("Produce type outside supported set (if testable)", "Unsupported produce message"),
    ("Two images that strongly disagree (if using mock, rerun until one appears)",
     "'uncertain' decision shown with guidance message"),
]

if __name__ == "__main__":
    print("Manual edge-case checklist — work through each row against the running app:\n")
    for i, (case, expected) in enumerate(CASES, 1):
        print(f"{i}. {case}\n   Expected: {expected}\n")