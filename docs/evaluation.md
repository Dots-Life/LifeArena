# Human evaluation

## What judges see

The [review panel](../src/life_arena/webapp/panel_api.py) shows the original request, its inputs and two submissions for the same task. Judges choose a winner, mark a tie or reject both submissions. They explain their choice before the panel reveals the model names.

## How we check consistency

We used a fixed random seed to [select pairs](../src/life_arena/vote_planning/planning.py) and [assign them to judges](../src/life_arena/vote_planning/assignments.py), including which submission appeared on the left. Some pairs went to multiple judges to measure agreement across reviewers.

To check whether judges made consistent choices, we showed some pairs to the same judge again after at least 15 minutes and 15 other comparisons. We reversed the left and right positions in about half of these repeats.

## How votes become scores

| Decision | Effect on the ranking |
|---|---|
| Prefer one submission | One win for the preferred submission and one loss for the other |
| Tie | Half a win for each side |
| Both unacceptable | Recorded separately and excluded from the fit |

The [panel](../src/life_arena/webapp/panel.py) excludes skips and repeat votes. It fits a [Bradley–Terry model](../src/life_arena/webapp/rating.py) to the remaining wins, losses and ties within each track. One virtual win and one virtual loss per entry stabilize estimates when votes are scarce.

Scores use an Elo scale centered at 1500. The panel reports a 95% confidence interval for each score. Reordering the same votes leaves the scores unchanged. Adding new comparisons can change earlier rankings. Scores from different tracks are not directly comparable.
