"""Controlled vocabulary: findings with synonyms, plus word lists for report language."""

CONCEPTS = {
    "pneumonia": {"exact": ["pneumonia", "pneumonias"],
                  "related": ["consolidation", "infiltrate", "infiltrates"]},
    "consolidation": {"exact": ["consolidation", "consolidations", "airspace disease",
                                "airspace opacity", "airspace opacities"],
                      "related": ["pneumonia", "opacity"]},
    "opacity": {"exact": ["opacity", "opacities", "infiltrate", "infiltrates"],
                "related": ["consolidation", "nodule"]},
    "pleural effusion": {"exact": ["pleural effusion", "pleural effusions", "effusion", "effusions"],
                         "related": []},
    "pneumothorax": {"exact": ["pneumothorax", "pneumothoraces"], "related": []},
    "cardiomegaly": {"exact": ["cardiomegaly", "cardiac enlargement", "enlarged heart",
                               "heart is enlarged", "heart size is enlarged",
                               "cardiac silhouette is enlarged", "enlarged cardiac silhouette"],
                     "related": []},
    "atelectasis": {"exact": ["atelectasis", "atelectases", "atelectatic"],
                    "related": ["scarring", "volume loss"]},
    "pulmonary edema": {"exact": ["pulmonary edema", "edema", "pulmonary oedema"],
                        "related": ["vascular congestion", "interstitial prominence"]},
    "emphysema": {"exact": ["emphysema", "copd", "chronic obstructive pulmonary disease"],
                  "related": ["hyperinflation", "hyperinflated", "hyperexpanded"]},
    "granuloma": {"exact": ["granuloma", "granulomas", "granulomata", "calcified granuloma",
                            "calcified granulomas"], "related": []},
    "nodule": {"exact": ["nodule", "nodules", "nodular opacity", "pulmonary nodule", "pulmonary nodules"], "related": ["mass", "granuloma"]},
    "scoliosis": {"exact": ["scoliosis"], "related": []},
    "fracture": {"exact": ["fracture", "fractures", "fractured"], "related": []},
    "hernia": {"exact": ["hernia", "hiatal hernia"], "related": []},
    "pulmonary embolism": {"exact": ["pulmonary embolism", "pulmonary emboli", "pulmonary embolus"],
                           "related": []},
    "bronchial wall thickening": {"exact": ["bronchial wall thickening", "peribronchial thickening",
                                            "peribronchial cuffing"], "related": []},
    "pericardial effusion": {"exact": ["pericardial effusion", "pericardial effusions"], "related": []},
    "lymphadenopathy": {"exact": ["lymphadenopathy", "adenopathy", "hilar adenopathy",
                                  "mediastinal adenopathy"], "related": []},
}

# Substrings expected in the dataset's `problems` column (independent ground truth for evaluation)
LABEL_KEYS = {
    "pneumonia": ["pneumonia"], "consolidation": ["consolidation"], "opacity": ["opacity"],
    "pleural effusion": ["effusion"], "pneumothorax": ["pneumothorax"],
    "cardiomegaly": ["cardiomegaly"], "atelectasis": ["atelectasis"],
    "pulmonary edema": ["edema"], "emphysema": ["emphysema", "chronic obstructive"],
    "granuloma": ["granuloma"], "nodule": ["nodule"], "scoliosis": ["scoliosis"],
    "fracture": ["fracture"], "hernia": ["hernia"],
    "lymphadenopathy": ["lymphadenopathy", "adenopathy"],
}

# A word directly before an alias that makes it a different finding
# ('pericardial effusion' is not a pleural effusion).
BLOCKED_PREFIX = {"pleural effusion": {"pericardial", "joint", "knee", "hip", "shoulder",
                                       "elbow", "ankle"}}

# Word lists used for mining triage and attribute extraction
NEG = {"no", "without", "negative for", "free of", "absence of", "absent", "not", "no evidence of"}
COORD = {"or", "and", "nor"}
UNCERTAIN = {"versus", "vs", "possible", "possibly", "probable", "probably", "likely", "may",
             "might", "could", "suspicious", "suggest", "suggests", "suggestive", "concerning",
             "cannot be excluded", "questionable", "differential", "consistent with",
             "compatible with"}
CHANGE = {"stable", "unchanged", "new", "increased", "decreased", "improved", "worsened",
          "resolved", "unresolved", "interval", "persistent", "progression", "prior",
          "previous", "since"}
SEVERITY = {"mild", "mildly", "moderate", "moderately", "severe", "severely", "small", "large",
            "trace", "minimal", "tiny", "marked", "extensive", "focal", "diffuse", "patchy",
            "multifocal"}
LATERALITY = {"right", "left", "bilateral", "bilaterally", "unilateral"}
LOCATION = {"upper", "middle", "lower", "lobe", "lobes", "base", "bases", "basilar", "apex",
            "apical", "hilar", "perihilar", "costophrenic", "retrocardiac", "lingula",
            "lingular", "zone"}

EXACT2CONCEPT = {a: c for c, v in CONCEPTS.items() for a in v["exact"]}
ALIASES = {a for v in CONCEPTS.values() for a in v["exact"] + v["related"]}


def related_concepts(concept):
    out = []
    for a in CONCEPTS[concept]["related"]:
        c = EXACT2CONCEPT.get(a)
        if c and c != concept and c not in out:
            out.append(c)
    return out


def check_lexicon():
    seen = {}
    for c, v in CONCEPTS.items():
        for a in v["exact"]:
            if a in seen and seen[a] != c:
                print("DUPLICATE exact alias:", a, seen[a], c)
            seen[a] = c
    print(len(CONCEPTS), "concepts,", len(seen), "exact aliases")