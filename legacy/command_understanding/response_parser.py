import json


def parse_response(raw_output):

    try:
        raw_output = raw_output.strip()

        start = raw_output.find("{")
        end = raw_output.rfind("}") + 1

        json_str = raw_output[start:end]

        return json.loads(json_str)

    except:
        return {
            "decision": "unknown",
            "instruction": "Unable to process",
            "reason": "Parsing error"
        }