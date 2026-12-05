"""Print browser checks for a release of the FreshView app."""
CASES = [
    ("Empty uploader", "Assess visible condition is disabled."),
    ("One Kinnaur strip", "One apple crop, one view, panel 4 of 9."),
    ("Two accepted banana views", "Two crops and a combined condition."),
    ("Three Kinnaur orientations", "Three apple crops and an uncertain combined decision."),
    ("Retake sample set", "Accepted views remain visible and a replacement is requested."),
    ("Apple and eggplant", "Each crop is visible and the app asks for photos of the same item."),
    ("Four photos", "Remove an extra file before assessment."),
    ("Damaged JPEG or oversized photo", "The app reports the input problem."),
    ("New assessment", "The files and results clear and the assess button is disabled."),
]


if __name__ == "__main__":
    for case, expected in CASES:
        print(f"{case}: {expected}")
