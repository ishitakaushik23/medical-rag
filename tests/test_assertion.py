from src.assertion import analyze


def labels(sentence):
    out = {}
    for m in analyze(sentence):
        out.setdefault(m["concept"], m["assertion"])
    return out


CASES = [
    ("No pneumonia.", "pneumonia", "ABSENT"),
    ("There is no pneumothorax.", "pneumothorax", "ABSENT"),
    ("No evidence of pneumothorax or pleural effusion.", "pneumothorax", "ABSENT"),
    ("No evidence of pneumothorax or pleural effusion.", "pleural effusion", "ABSENT"),
    ("Absence of pneumothorax.", "pneumothorax", "ABSENT"),
    ("Pneumonia is not seen.", "pneumonia", "ABSENT"),
    ("Lungs are clear without pneumonia or effusion.", "pneumonia", "ABSENT"),
    ("Lungs are clear without pneumonia or effusion.", "pleural effusion", "ABSENT"),
    ("No pneumothorax, effusion, or emphysema.", "emphysema", "ABSENT"),
    ("No focal consolidation, pleural effusion, or pneumothorax.", "consolidation", "ABSENT"),
    ("No focal consolidation, pleural effusion, or pneumothorax.", "pneumothorax", "ABSENT"),
    ("Emphysema without acute findings.", "emphysema", "PRESENT"),
    ("Without acute disease, there is emphysema.", "emphysema", "PRESENT"),
    ("No effusion, but pneumonia is present.", "pneumonia", "PRESENT"),
    ("No effusion, but pneumonia is present.", "pleural effusion", "ABSENT"),
    ("Cardiomegaly with no pleural effusion.", "cardiomegaly", "PRESENT"),
    ("Cardiomegaly with no pleural effusion.", "pleural effusion", "ABSENT"),
    ("Pneumonia is present, pneumothorax is not seen.", "pneumonia", "PRESENT"),
    ("Pneumonia is present, pneumothorax is not seen.", "pneumothorax", "ABSENT"),
    ("No pneumothorax, possible small effusion.", "pneumothorax", "ABSENT"),
    ("No pneumothorax, possible small effusion.", "pleural effusion", "UNCERTAIN"),
    ("Presence of a small pleural effusion.", "pleural effusion", "PRESENT"),
    ("Granulomas are present in the left upper lobe.", "granuloma", "PRESENT"),
    ("The heart is enlarged.", "cardiomegaly", "PRESENT"),
    ("No change in pneumonia.", "pneumonia", "PRESENT"),
    ("No significant interval change in the right lower lobe pneumonia.", "pneumonia", "PRESENT"),
    ("Pneumonia, improved from prior.", "pneumonia", "PRESENT"),
    ("Persistent pneumonia.", "pneumonia", "PRESENT"),
    ("Pneumonia has not resolved.", "pneumonia", "PRESENT"),
    ("Pneumonia has resolved.", "pneumonia", "RESOLVED"),
    ("Interval resolution of pneumonia.", "pneumonia", "RESOLVED"),
    ("Pneumonia is no longer seen.", "pneumonia", "RESOLVED"),
    ("Findings may represent pneumonia.", "pneumonia", "UNCERTAIN"),
    ("Pneumonia cannot be excluded.", "pneumonia", "UNCERTAIN"),
    ("Atelectasis versus pneumonia.", "pneumonia", "UNCERTAIN"),
    ("Atelectasis versus pneumonia.", "atelectasis", "UNCERTAIN"),
    ("no pneumothorax", "pneumothorax", "ABSENT"),
    ("without pneumothorax", "pneumothorax", "ABSENT"),
    ("pneumothorax not seen", "pneumothorax", "ABSENT"),
    ("possible pneumonia", "pneumonia", "UNCERTAIN"),
    ("cases with cardiomegaly", "cardiomegaly", "PRESENT"),
    ("Is there any evidence of pneumothorax?", "pneumothorax", "PRESENT"),
    ("show cases where there is no effusion", "pleural effusion", "ABSENT"),
]


def test_assertions():
    bad = []
    for sent, concept, want in CASES:
        got = labels(sent).get(concept, "NOT_FOUND")
        if got != want:
            bad.append(f"{sent!r} [{concept}] want {want}, got {got}")
    assert not bad, "\n" + "\n".join(bad)


def test_attributes():
    m = analyze("Small right pleural effusion.")[0]
    assert (m["severity"], m["laterality"]) == ("small", "right")
    m = analyze("Calcified granuloma in the left upper lobe.")[0]
    assert (m["laterality"], m["location"]) == ("left", "upper lobe")
    assert analyze("Bilateral pleural effusions.")[0]["laterality"] == "bilateral"
    assert analyze("No change in pneumonia.")[0]["change"] == "stable"


def test_blocked_prefix():
    assert "pleural effusion" not in labels("Small pericardial effusion.")
