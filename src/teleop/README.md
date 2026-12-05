# Quest teleop (vendored)

These files come from `dev2703/E-Slopper` at `quest-teleop` commit
`be762a1ee12455ec9adf38a4bb7d217d6c08be52`, unchanged:
`quest_math.py`, `quest_server.py`, `quest_device.py`, `scene_export.py`,
`web/index.html`, and `tools/fake_quest.py`, `tools/lan_relay.py`,
`tests/test_quest_math.py` at the repository root. That branch's
`docs/teleop/README.md` covers headset setup (developer mode, `adb reverse`,
Wi-Fi flags), the controls and the latency to expect.

In BotBowl the device drives the button-press digital cousin instead of an
Isaac Lab manager environment: [`src/button_teleop.py`](../button_teleop.py)
plays each failure mode and hands the operator the arm at the supervisor's
takeover. `QuestDevice` deltas move the jaw tip through the same IK the
scripted expert uses, so scripted and Quest corrections land in the same
dataset format, told apart by `sim.control_source` (1 scripted, 4 Quest).

| Control | During a correction |
|---|---|
| Grip (hold) | Clutch: the jaw tip follows your hand. After the takeover buzz, release and squeeze again. |
| Trigger | Close the jaws while pulled. |
| A | Pause or resume. |
| B | Give up on this episode. |

The episode ends by itself once the asked e-stop has been pressed most of
its stroke and has come back up.
