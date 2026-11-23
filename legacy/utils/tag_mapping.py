TAG_DATA = {

    # -----------------------------------
    # ENTRANCE
    # -----------------------------------

    0: {
        "location": "entrance",

        "context":
        "You are at the main entrance of the CSED building.",

        "nearby":
        ["main_atrium", "entrance_elevator"],

        "safety":
        "People may enter and exit frequently. Stay alert."
    },

    # -----------------------------------
    # ENTRANCE ELEVATOR
    # -----------------------------------

    1: {
        "location": "entrance_elevator",

        "context":
        "Elevator detected near entrance.",

        "nearby":
        ["entrance", "main_atrium"],

        "safety":
        "Wait for elevator doors carefully."
    },

    # -----------------------------------
    # MAIN ATRIUM
    # -----------------------------------

    2: {
        "location": "main_atrium",

        "context":
        "You are in the central atrium seating area.",

        "nearby":
        [
            "lecture_theatre",
            "central_stairs",
            "corridor_left",
            "corridor_right"
        ],

        "safety":
        "Open seating area ahead. Chairs and people may block path."
    },

    # -----------------------------------
    # CENTRAL STAIRS
    # -----------------------------------

    3: {
        "location": "central_stairs",

        "context":
        "Central staircase detected.",

        "nearby":
        [
            "stairs_elevator",
            "main_atrium",
            "second_floor_landing"
        ],

        "safety":
        "Stairs ahead. Hold railing and move carefully."
    },

    # -----------------------------------
    # STAIRS SIDE ELEVATOR
    # -----------------------------------

    4: {
        "location": "stairs_elevator",

        "context":
        "Elevator detected near staircase area.",

        "nearby":
        [
            "central_stairs",
            "main_atrium"
        ],

        "safety":
        "Elevator doors may open suddenly."
    },

    # -----------------------------------
    # LEFT CORRIDOR
    # -----------------------------------

    5: {
        "location": "corridor_left",

        "context":
        "You are in the left academic corridor.",

        "nearby":
        [
            "washroom_left",
            "csed_lab",
            "main_atrium"
        ],

        "safety":
        "Long corridor ahead. Watch for room doors opening."
    },

    # -----------------------------------
    # RIGHT CORRIDOR
    # -----------------------------------

    6: {
        "location": "corridor_right",

        "context":
        "You are in the right academic corridor.",

        "nearby":
        [
            "washroom_right",
            "main_atrium"
        ],

        "safety":
        "Maintain direction carefully in corridor."
    },

    # -----------------------------------
    # LEFT WASHROOM
    # -----------------------------------

    7: {

    "location": "boys_washroom",

    "context":
    "Boys washroom nearby at corridor end.",

    "nearby":
    [
        "academic_corridor"
    ],

    "safety":
    "Floor may be wet near washroom entrance."
},

    # -----------------------------------
    # RIGHT WASHROOM
    # -----------------------------------

   8: {

    "location": "girls_washroom",

    "context":
    "Girls washroom nearby at opposite corridor end.",

    "nearby":
    [
        "academic_corridor"
    ],

    "safety":
    "Wet floor possible near washroom area."
}, 8: {
        "location": "washroom_right",

        "context":
        "Washroom area nearby on the right side.",

        "nearby":
        [
            "corridor_right"
        ],

        "safety":
        "Wet floor possible near washroom."
    },

    # -----------------------------------
    # LECTURE THEATRE
    # -----------------------------------

    9: {
        "location": "lecture_theatre",

        "context":
        "Lecture theatre entrance detected.",

        "nearby":
        [
            "main_atrium"
        ],

        "safety":
        "Crowded area possible during lectures."
    },

    # -----------------------------------
    # CSED LAB
    # -----------------------------------

    10: {
        "location": "csed_lab",

        "context":
        "Computer Science laboratory detected.",

        "nearby":
        [
            "corridor_left"
        ],

        "safety":
        "Students may enter or exit laboratory suddenly."
    },

    # -----------------------------------
    # EXIT GATE
    # -----------------------------------

    11: {
        "location": "exit_gate",

        "context":
        "Building exit detected.",

        "nearby":
        [
            "central_stairs"
        ],

        "safety":
        "Outdoor area ahead. Surface may change."
    },

    # -----------------------------------
    # SECOND FLOOR LANDING
    # -----------------------------------

    12: {
        "location": "second_floor_landing",

        "context":
        "You are on the second floor near staircase landing.",

        "nearby":
        [
            "hod_office",
            "central_stairs"
        ],

        "safety":
        "Stay close to corridor side while walking."
    },

    # -----------------------------------
    # HOD OFFICE
    # -----------------------------------

    13: {
        "location": "hod_office",

        "context":
        "Head of Department office nearby on the right side.",

        "nearby":
        [
            "second_floor_landing"
        ],

        "safety":
        "Quiet administrative area."
    }
}