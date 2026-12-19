"""Supervised classifier over extracted features."""
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def build_classifier():
    """Create an SVM with probability estimates.

    Training requires patient-level feature vectors and reference labels.
    Split by patient (never by slice) to avoid data leakage.
    """
    return make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", probability=True,
            random_state=42)
    )
