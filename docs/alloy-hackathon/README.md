# Alloy hackathon proposal for B601-RS pin pick-and-place

Can Alloy identify where a pin pick went wrong early enough for an operator to correct it? Can the same recordings tell us how far the arm got and how likely the current policy is to finish? This is a proposed experiment on our custom B601-RS with a side camera and thin SROI grippers. The repository’s [Antioch bowling scene](../../src/bowling_scene.py) sets up a table and five 7 in pins from [its configuration](../../config/bowling_scene.yaml), and its `pins_stand` scenario checks that they stand. The first milestone uses real arm recordings.

## First milestone

Pick one pin from varied starting positions and orientations and place it in a fixed target. Use a shallow bowl if the side camera can see the pin settle inside it, or mark a target on the table. For this trial, count a success when the gripper withdraws and the released pin stays inside the target for one second. Reserve several starting layouts for evaluation before collecting corrections.

Start with a clean pick, an empty grasp, and a pick that lifts then slips, when available. Open the first two side by side in Alloy Replay. The milestone is a reviewer being able to follow Alloy’s suggested timestamp to the original dataset frame and identify a feasible correction there.

## Record once for replay and training

Propose one MCAP per episode. Use a shared time base and preserve the identifiers from the training dataset. [Alloy recording guidance](https://docs.usealloy.ai/docs/get-started/getting-good-results)

| Record | Why it matters |
| --- | --- |
| Episode ID, source frame index, capture timestamp | Join a replay finding to the exact observation and action in the dataset. |
| Side-camera frames, joint commands and measured joint positions, gripper commands and measured opening where available | See whether the jaws closed on the pin and whether the pin moved with the arm. Check alignment by matching visible jaw closure to its trace. |
| Gripper current or effort, if exposed by the driver, with units | Cross-check a suspected contact or slip against the video. |
| Starting layout, target, policy version, control source and takeover time | Recreate an attempt and distinguish autonomous behaviour from expert recovery. |

Have an operator record the outcome, likely failure mode, and acceptable takeover window independently. Keep that review separate from the input to Alloy’s discovery pass.

## Find the failure and collect a correction

Give Alloy the success criterion and a mixed batch of runs. A starting prompt for the agent is:

> Compare the attempts and group recurring behaviours. For each suspected failure, return the episode ID, earliest visible deviation, first frame where the failure is clear, and last frame where an operator could still intervene usefully. Give the source frame indices, timestamps, a Replay link, and the image or telemetry evidence. Mark uncertain findings and explain what is obscured.

For example, if the jaws close and the wrist rises while the pin stays on the table, the evidence supports an empty grasp. If the pin first rises with the jaws and later falls, inspect the earlier grip and transfer. Once a reviewer confirms a recurring pattern, save it as an [Alloy Scenario](https://docs.usealloy.ai/docs/use-cases/scenarios) and check whether it recurs after the update.

**Offline correction.** Rewind the recording to the reviewed frame. If an expert can specify a next action in the policy’s action space, pair it with that original observation and retain the original policy action for comparison.

**DAgger-style collection.** Recreate the layout, run the policy, and have the expert take over when the flagged state recurs. Record recovery actions with the observations from this new attempt and link it to the original episode and frame. Add the expert pairs to the training set, retrain, and track the new policy version.

## Label progress and estimate policy value

Ask Alloy to propose frame intervals for **approach**, **grasp attempt**, **lifted with gripper**, **carried over target**, and **released and settled**. Save episode ID, start and end frames, stage, and supporting evidence for each interval. Allow repeated stages on a retry, a return to an earlier stage after a drop, and an unknown label during occlusion. Have a reviewer check the boundaries. A closed gripper alone is insufficient evidence for a lift.

With a terminal reward of 1 for success and 0 for failure, an undiscounted value estimate answers *how likely is this policy to finish unaided from here?* For a first baseline, take the first visit to each stage in each uninterrupted autonomous rollout of the same policy. Report successes divided by visits, with the counts. Collect evaluation rollouts under a consistent intervention protocol and track interrupted runs separately because their unaided outcome is unknown. Successful demonstrations alone can seed the progress labels. Estimating value needs variation in autonomous outcomes.

If enough runs accumulate, train a predictor using only video and telemetry available up to the prediction time. Split by whole episode and starting layout. A pin slipping over the bowl is a useful test case because it has reached an advanced stage and may still have a low chance of success.

## Evaluate on the reserved layouts

| Question | What to report |
| --- | --- |
| Did Alloy find useful correction points? | Failures caught out of reviewed failures, clean runs flagged out of clean runs, and suggested takeover frames inside the operator’s window out of reviewed suggestions. |
| Are the progress labels usable? | Agreement with reviewed stages and transition timing error in frames, including drops, retries, and obscured views. |
| Does value predict success? | Compare held-out success frequency with predicted probability and with the policy’s overall success-rate baseline. Include run counts. |
| Did the correction help? | Run both policy versions on the same reserved layouts. Show successful placements and recurrences of the targeted failure out of attempts for each version. |

For the demo, pair the original failure at the suggested rewind frame with the recorded expert correction and a fresh autonomous attempt. Show the held-out counts alongside the replay so the audience can see how representative that attempt was.
