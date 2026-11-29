# Similarity-binned analysis (qwen3vl4b-q8)

## 1. What the released split contains

- low_level_instructions.json: 2401 episodes, 53 apps
- episodes used as queries: 2252; episodes that appear only as supports, never as queries: 149
- train: 2001 queries, 44 apps, min avg_similarity = 0.609
- test: 251 queries, 9 apps, min avg_similarity = 0.613
- split of the supports used by test queries: {'test': 1506}
- query used as its own support: 0
- test 1-shot: mutual pairs (A is B's demo and B is A's demo): 64 pairs, covering 128 of 251 test queries

## 2. How close is the 1-shot demo to the test query?

- MiniLM instruction similarity (n=251 test queries): median 0.792, IQR 0.736-0.857
  - share with similarity >= 0.8: 47.4%
  - share with similarity >= 0.85: 27.5%
  - share with similarity >= 0.9: 15.1%
  - share with similarity >= 0.95: 6.0%
- character-level overlap of the two instructions (difflib ratio): median 0.682; >= 0.8 for 29.5% of queries

Closest five pairs:

- sim 1.000 | Q: Open Youtube Music. Open "Settings". Change the quality of the music video to 360p.
  D: Open Youtube Music. Open "Settings". Change the quality of the music video to 360p.
- sim 1.000 | Q: Open Youtube Music. Open "Settings". Change the quality of the music video to 360p.
  D: Open Youtube Music. Open "Settings". Change the quality of the music video to 360p.
- sim 0.990 | Q: Open Youtube Music. Open "Settings". Change the quality of the music audio to the medium bitrate.
  D: Open Youtube Music. Open "Settings". Change the quality of the music audio to the highest bitrate.
- sim 0.990 | Q: Open Youtube Music. Open "Settings". Change the quality of the music audio to the highest bitrate.
  D: Open Youtube Music. Open "Settings". Change the quality of the music audio to the medium bitrate.
- sim 0.990 | Q: Open Youtube Music. Search the band "Maroon 5" and play the first song from their top hits list.
  D: Open Youtube Music. Search the artist "Maroon 5" and play the first song from their top hits list.

Five pairs nearest the median:

- sim 0.792 | Q: Open Microsoft To Do. Create a new task in the 'Work' list named 'Prepare for the presentation' and set the due date to next Thursday.
  D: Open Microsoft To Do. Create a new task in the 'Study' list named 'Prepare for the exam' and set the due date to this Friday.
- sim 0.791 | Q: Open NBC_News. Navigate in the application and find the "Sports" section. Open the top story.
  D: Open NBC_News. Tap on "Sports", find a news item on "basketball", and share it via email.
- sim 0.793 | Q: Open Signal. Send the current location to the group 'lunch'.
  D: Open Signal. Create a group named 'lunch' with Johnson and Bruce. And send a message 'this is the group' to the group.
- sim 0.793 | Q: Open Signal. Create a group named 'lunch' with Johnson and Bruce. And send a message 'this is the group' to the group.
  D: Open Signal. Send the current location to the group 'lunch'.
- sim 0.795 | Q: Open Microsoft To Do. Create a new task named 'lunch at subway' and set the reminder time at 12PM today.
  D: Open Microsoft To Do. Create a new common task named 'grocery shopping' and set the reminder time at today 6PM.

## 3. k-shot gain by demo similarity

Bins use the split's own `avg_similarity` for that k (mean MiniLM similarity of the k demos). Accuracy is step-level Full match; CI is a 95% bootstrap over episodes.

### k = 1

| similarity bin | queries | steps | Booking share | 0-shot | k-shot | gain | 95% CI |
|---|---|---|---|---|---|---|---|
| 0.6-0.7 | 37 | 557 | 43% | 62.5 | 69.3 | +6.8 | +3.8 to +10.1 |
| 0.7-0.8 | 95 | 1297 | 37% | 72.1 | 79.4 | +7.3 | +5.6 to +9.2 |
| 0.8-0.9 | 81 | 1169 | 47% | 67.6 | 73.1 | +5.6 | +3.8 to +7.5 |
| 0.9-1.0 | 38 | 446 | 26% | 67.5 | 74.2 | +6.7 | +3.3 to +10.9 |

Within-app median split (removes app mix as a confound): lower-similarity half gain +7.2 (steps 1655), upper half gain +6.0 (steps 1814).
Episode-level Spearman rho(similarity, gain) = -0.040 (n = 251 episodes).

### k = 2

| similarity bin | queries | steps | Booking share | 0-shot | k-shot | gain | 95% CI |
|---|---|---|---|---|---|---|---|
| 0.6-0.7 | 56 | 805 | 43% | 65.0 | 73.2 | +8.2 | +6.0 to +10.5 |
| 0.7-0.8 | 118 | 1707 | 46% | 70.6 | 77.2 | +6.6 | +4.9 to +8.1 |
| 0.8-0.9 | 60 | 782 | 29% | 67.3 | 75.4 | +8.2 | +6.0 to +11.0 |
| 0.9-1.0 | 17 | 175 | 15% | 68.6 | 80.0 | +11.4 | +6.1 to +17.7 |

Within-app median split (removes app mix as a confound): lower-similarity half gain +7.9 (steps 1683), upper half gain +7.2 (steps 1786).
Episode-level Spearman rho(similarity, gain) = 0.041 (n = 251 episodes).

### k = 3

| similarity bin | queries | steps | Booking share | 0-shot | k-shot | gain | 95% CI |
|---|---|---|---|---|---|---|---|
| 0.6-0.7 | 73 | 1091 | 49% | 66.0 | 74.2 | +8.2 | +6.2 to +10.2 |
| 0.7-0.8 | 129 | 1820 | 43% | 71.0 | 77.2 | +6.2 | +4.6 to +7.9 |
| 0.8-0.9 | 44 | 516 | 15% | 64.7 | 77.7 | +13.0 | +9.7 to +17.1 |
| 0.9-1.0 | 5 | 42 | 0% | 64.3 | 81.0 | +16.7 | +11.1 to +27.5 |

Within-app median split (removes app mix as a confound): lower-similarity half gain +7.7 (steps 1680), upper half gain +8.2 (steps 1789).
Episode-level Spearman rho(similarity, gain) = 0.109 (n = 251 episodes).

## 4. Where does the gain come from: launching the app vs. in-app steps

Launch steps = every step up to and including the first step whose `action_description` says it opens the app (home screen / app drawer navigation plus the icon click). Everything after is in-app.

Episodes without an explicit open step: 0 of 251; median launch steps per episode: 3.

| k | part | steps | 0-shot | k-shot | gain | 95% CI | share of total gain |
|---|---|---|---|---|---|---|---|
| 1 | launch | 709 | 68.1 | 95.5 | +27.4 | +24.7 to +30.1 | 85% |
| 1 | in-app | 2760 | 68.5 | 69.7 | +1.2 | -0.0 to +2.6 | 15% |
| 2 | launch | 709 | 68.1 | 97.9 | +29.8 | +27.3 to +32.4 | 81% |
| 2 | in-app | 2760 | 68.5 | 70.4 | +1.8 | +0.6 to +3.1 | 19% |
| 3 | launch | 709 | 68.1 | 98.3 | +30.2 | +27.6 to +32.7 | 78% |
| 3 | in-app | 2760 | 68.5 | 70.7 | +2.2 | +0.8 to +3.6 | 22% |

Launch steps that 1-shot fixes: {'type right, SWIPE direction fixed': 194}

