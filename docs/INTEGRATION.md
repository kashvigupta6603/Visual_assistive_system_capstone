# Integration contracts

Source of truth: `assistive/contracts.py` (data classes) and `assistive/server.py` (routes).

## Coordinate frames (handover §4.3)

| Frame | Units | Used by | Rule |
|---|---|---|---|
| Image (normalised) | 0..1, origin top-left | tag corners, detection boxes sent to the browser | Team 1 infers on a 416x416 resize; boxes are divided by 416 so they are resolution independent |
| Map floor | metres, per floor, node `x`,`y` | planner heuristic, turn directions, map drawing | schematic; **not** derived from the camera |
| Tag -> node | id mapping (`apriltags.json`) | localization | **detecting a tag = "you are at that node"**; no camera-to-map transform exists. Pixel positions are never used as map positions |

## Perception output - `Detection`
`label, confidence, box[x1,y1,x2,y2] (normalised), position left|center|right, distance very close|close|far|unknown, distance_calibrated=false`
`PerceptionResult.ran` lists analyses that really ran for that frame (absent = not analysed, never "nothing there").

## Localization output - `localization` in every response
`state none|fresh|stale|lost, age (s), source camera|simulation|none, simulated, node{id,name,floor,x,y}`
fresh <= 8 s, stale <= 30 s, lost beyond (`navigation_config.py`). Stale: instructions carry a caveat. Lost: no directions are given, an urgent message is spoken once, and the next tag recovers.

## Navigation output - `navigation`
`state idle|planning|navigating|rerouting|arrived|cancelled|error, destination{id,name,floor}, route_ids[], route_index, progress, reroutes, instruction{text,direction,distance,landmark,context,from,to,index,total}, pending_destination, pending_choice[]`

## Events (`/api/events?since=N`, also inside every response)
`{seq, kind speech|log, text, priority urgent|normal|info, category instruction|warning|status|answer|error, ts, data}`.
The frontend speaks `kind=speech` only, dedups by `seq`, and `urgent` cancels current speech.

## Command result
`{ok, intent, message, needs_clarification, candidates[], data{...}, events[], last_seq}`

## Failure matrix (handover §4.4)

| Situation | Behaviour |
|---|---|
| Undecodable / missing frame | HTTP 400 `invalid_frame`; 5 in a row -> spoken notice |
| Dark / blurry frame, no tag visible | one spoken hint per 5 s (not when a tag is visible) |
| Unregistered tag | ignored, listed in `unknown_tags`, logged |
| Misread far tag | not trusted until seen 3 times in a row (neighbours accepted at once) |
| Tag not seen for a while | stale (caveat) -> lost (no directions, urgent notice) |
| Destination unknown | rejected with "did you mean" suggestions |
| Destination ambiguous | numbered question; answer by number or name; expires after 30 s |
| Destination before localization | remembered; starts automatically on the first tag |
| No route / blocked | explicit message, nothing started |
| Left the route | reroute (max 10, then stops and says so) |
| Models missing | feature off, reported in `/api/health`; navigation continues |
| Voice unavailable | HTTP 503 `voice_unavailable`; typed commands work |
| Perception stale (>2 s) | detections dropped, never shown as current |
| Simulation | always flagged `simulated`, badge in UI, can be disabled |

## Safety wording
Warnings say "I can see…", never "the path is clear". An obstacle warning needs: label not in an ignore list,
confidence >= 0.45, depth category "very close", **and** box height >= 35 % of the frame; repeated at most every 5 s.
