"""AWS Lambda entry point: the same FastAPI app, adapted by Mangum.

Mangum would run the lifespan handler on every invocation, which would reload
the model each time. Instead the model is loaded here at import time, which
happens once per cold start; warm invocations reuse it.
"""

from mangum import Mangum

from app.main import app, load_model

load_model()
handler = Mangum(app, lifespan="off")
