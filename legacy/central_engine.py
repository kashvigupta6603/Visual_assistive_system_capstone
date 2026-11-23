from vision.apriltag_detector import detect_tag

from navigation.navigation_engine import navigate

from command_understanding.context_builder import build_context

from command_understanding.prompt_builder import build_prompt

from command_understanding.llm_engine import run_llm

from command_understanding.response_parser import parse_response


def process_system(user_input):

    # -----------------------------------
    # STEP 1: Detect current location
    # -----------------------------------

    location_data = detect_tag()

    if location_data:

        current_location = location_data["location"]

        location_context = location_data["context"]

    else:

        current_location = "unknown"

        location_context = "Location not detected"

    # -----------------------------------
    # STEP 2: Destination understanding
    # TEMPORARY LOGIC
    # -----------------------------------

    destination = None

    if "washroom" in user_input.lower():

        destination = "washroom"

    elif "stairs" in user_input.lower():

        destination = "stairs"

    elif "exit" in user_input.lower():

        destination = "entrance"

    # -----------------------------------
    # STEP 3: Navigation planning
    # -----------------------------------

    navigation_data = None

    if destination and current_location != "unknown":

        navigation_data = navigate(
            current_location,
            destination
        )

    # -----------------------------------
    # STEP 4: Build unified context
    # -----------------------------------

    context = build_context(
        user_input=user_input,

        location=current_location,

        navigation_options=navigation_data["instructions"]
        if navigation_data else [],

        extra_context={
            "location_context": location_context
        }
    )

    # -----------------------------------
    # STEP 5: Build LLM prompt
    # -----------------------------------

    prompt = build_prompt(context)

    # -----------------------------------
    # STEP 6: Run reasoning engine
    # -----------------------------------

    raw_output = run_llm(prompt)

    # -----------------------------------
    # STEP 7: Parse response
    # -----------------------------------

    final_response = parse_response(raw_output)

    return final_response