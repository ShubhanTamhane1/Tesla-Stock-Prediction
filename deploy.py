import sagemaker
from sagemaker.sklearn.model import SKLearnModel
from sagemaker import image_uris
from datetime import datetime, timezone

REGION = "us-east-1"
ROLE_ARN = "arn:aws:iam::711387109323:role/sagemaker-execution-role-shubhan"
MODEL_URI = "s3://sagemaker-models-shubhan-1/models/svm_model.tar.gz"
INSTANCE_TYPE = "ml.m5.large"

# pick a newer framework version (NumPy 2 ready)
CANDIDATES = ["1.5-1", "1.4-1"]  # try these in order
FRAMEWORK_VERSION = None
IMAGE_URI = None

for v in CANDIDATES:
    try:
        IMAGE_URI = image_uris.retrieve(
            framework="sklearn", region=REGION, version=v, py_version="py3"
        )
        FRAMEWORK_VERSION = v
        break
    except Exception:
        continue
if not IMAGE_URI:
    raise RuntimeError("Could not resolve a suitable scikit-learn image. Try another version.")

sess = sagemaker.Session()

model_name = f"tesla-svm-model-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
endpoint_name = f"tesla-svm-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

sklearn_model = SKLearnModel(
    name=model_name,
    model_data=MODEL_URI,
    role=ROLE_ARN,
    entry_point="inference.py",          # your existing script
    framework_version=FRAMEWORK_VERSION, # keep for bookkeeping
    py_version="py3",
    image_uri=IMAGE_URI,                 # pin the newer image explicitly
    sagemaker_session=sess,
)

print("Deploying endpoint:", endpoint_name, "with image", IMAGE_URI)
predictor = sklearn_model.deploy(
    instance_type=INSTANCE_TYPE,
    initial_instance_count=1,
    endpoint_name=endpoint_name,
)
print("InService endpoint:", endpoint_name)
