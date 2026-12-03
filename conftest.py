import os

os.environ["ASSISTIVE_LLM"] = "0"   # tests must never call the cloud model
import os as _os; _os.environ.pop('ASSISTIVE_TOKEN', None)
