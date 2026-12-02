# Annotations

`milk_annotation.csv` (1031 rows, semicolon separated) is the per-clip annotation
table used throughout the paper.

| column | meaning |
|---|---|
| `data` | always `milk` |
| `subject` | pseudonymous participant identifier (`sub001` ... ) |
| `video` | milk product, `A`..`G` |
| `example_video` | legacy column, unused (always 0) |
| `expression_reported_score` | self-reported liking score shown to the participant (0-100) |
| `sensory_reported_score` | sensory score recorded during the session |
| `label` | 5-point hedonic class, `1`..`5`, derived from the liking score |

## Note on the row count

The table has 1031 rows but 1030 unique `(subject, video)` pairs: `sub180_G`
appears twice with identical values. The feature archives contain 1030 files, so the
duplicate row does not contribute a second clip. Analyses reported in the paper pool
predictions over the 1030 unique clips; `tools/check_release.py` prints the duplicate
and verifies that the feature file set matches the unique clips exactly.

## Privacy

Participant identifiers are pseudonymous. The mapping from `subXXX` to consent
records is held by the authors and is not released. No names, dates of birth,
contact details or video frames are contained in this table.
