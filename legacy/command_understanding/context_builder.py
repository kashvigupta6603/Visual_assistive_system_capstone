def build_context(
    user_input,
    objects=None,
    location=None,
    navigation_options=None,
    extra_context=None
):
    """
    Builds unified context from all modules.

    This function DOES NOT create data.
    It only organizes data received from:
    - Whisper (user_input)
    - YOLO (objects)
    - Navigation module
    """

    context = {
        "user_input": user_input,

        "environment": {
            "location": location if location else "unknown",
            "objects": objects if objects else [],
            "navigation_options": navigation_options if navigation_options else []
        },

        "extra": extra_context if extra_context else {}
    }

    return context