# inference.py
import os, sys
import numpy as np

# --- NumPy 2.x pickle -> NumPy 1.x container compatibility ---
# If the container only has numpy==1.x, alias numpy._core.* to numpy.core.*
try:
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    sys.modules.setdefault("numpy._core.multiarray", _np_core.multiarray)
    sys.modules.setdefault("numpy._core.umath", _np_core.umath)
except Exception:
    pass
# ----------------------------------------------------------------

import joblib
import pandas as pd

def model_fn(model_dir):
    """Load the model from disk"""
    model_path = os.path.join(model_dir, "svm_model.joblib")
    return joblib.load(model_path)

def input_fn(request_body, request_content_type):
    """Parse incoming data"""
    if request_content_type == "application/json":
        # request_body should be a dict of feature_name -> value
        return pd.DataFrame([request_body])
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Make a prediction"""
    return model.predict(input_data)

def output_fn(prediction, content_type):
    """Return the prediction result"""
    # Return simple text; you can switch to JSON if you prefer
    return str(prediction[0])
