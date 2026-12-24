# AI-use log

Tool: Claude (Anthropic), used from project design to the final report.

## Who did what

| Part | Me | Claude |
|---|---|---|
| Research direction | Chose to base the project on a talk about training search agents with off-policy RL, rejected the earlier plan, compared it with V-JEPA topics and came back to search agents | Asked for quick paper code reproductions and fast baseline testing |
| Design decisions | Set the scope, budget and deadline; approved the design; chose the GPUs and the follow-up runs | Proposed the options, the 3-point decision rule and the statistics |
| v1 code | Reviewed it later (see v2) | Drafted the file structure, class and method definitions, code and tests |
| v2 corrections | Supplied written instructions that listed the problems and specified the new losses, parameters, sampling modes, metrics and tests. _State here how you wrote these, including any other AI tool_ | Implemented my designs |
| Experiments | Supplied the settings and run assignments for the pilot, the v2 runs and the three extensions; signed in to and paid for RunPod | Launched, monitored and stopped the runs; collected the results |
| Analysis | Asked for the train/test leakage check and for weak points in the tests; chose the comparisons and tables | Wrote the analysis scripts, computed the results, drafted the interpretation |
| Figures | Specified both figures: panels, axes and sizes | Wrote the plotting code |
| Report | Supplied the outline, style rules and required claims | Drafted the text; changed claims that the data did not support |

## Excerpts from the conversation

These are my own messages, quoted as sent. Claude's side is summarised, not quoted.


**Checking my understanding**
> "I'm not understanding the update rules… I need a small toy math example in the diagrams…"

Claude worked through a four-rollout example. A version of it is Table 1 in the report.

**Testing the setup**
> "Is our validation test different from our training set? Really adverserially test this"

Claude checked for shared questions, answers and paragraphs, and found no shared questions.

**Looking for weaknesses**
> "What have the results so far shown us so far in terms where our tests are weak."

This led to the search-more prompt control and the lower learning rate for OAPL.

**Pushing for something of my own**
> "All of my RL optmizations so far have been techniques copied by someone else. Let's brainstorm our own RL technique to try and beat everything we have so far."

Claude proposed three ideas. None was run.

**Correcting v1**
> "I found a lot of bugs in the code. Follow the pasted instructions exactly."

The instructions covered length normalisation, truncated importance weights, the search limit, group sampling, training metrics and tests. Claude implemented them as v2.

## What I checked myself

_Only you can fill this in. For example: which code you read, which cited papers you opened, which numbers you compared with the result files, and which parts of the report you rewrote._