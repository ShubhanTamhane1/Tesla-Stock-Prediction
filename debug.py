import boto3
REGION = "us-east-1"
ENDPOINT_NAME = "tesla-svm-20250908-180650"

sm = boto3.client("sagemaker", region_name=REGION)
try:
    cfg = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointConfigName"]
    pv = sm.describe_endpoint_config(EndpointConfigName=cfg)["ProductionVariants"][0]
    model_name = pv["ModelName"]
except Exception:
    cfg = model_name = None

try: sm.delete_endpoint(EndpointName=ENDPOINT_NAME)
except Exception: pass
if cfg:
    try: sm.delete_endpoint_config(EndpointConfigName=cfg)
    except Exception: pass
if model_name:
    try: sm.delete_model(ModelName=model_name)
    except Exception: pass
