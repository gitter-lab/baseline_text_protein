# UniRef50 identity (Table 5)

`per_sample.csv` records each method/sample's best hit and search status
(`hit`, `no_hit`, or `not_queried`). `sequence_matches_current` records whether
the searched sequence matched the current output when the data was exported.
Hits are ranked by bit score,
identity, E-value, query coverage, target coverage, alignment length, then
target ID. Database and search details are in `metadata.json`.

- `summary.csv` (reported in paper Table 5) includes only canonical sequences
  of length >= 10 whose searched sequence exactly matches the method output.
- `cached_summary.csv` additionally retains queries whose searched sequence
  differed after non-canonical residue handling.

Report `queried_n` alongside the scores. Coverage varies by method.
`unavailable_n` counts missing searches and, in `summary.csv`, searches of
different sequences. These cases are excluded from the statistics.

Identity mean, median, and population standard deviation use hits only.
The >90%, <30%, and no-hit percentages use all included queries as the
denominator. Missing searches are not counted as no hits, and no-hit queries
are not assigned zero identity. Thresholds are strict >90 and <30.

From the repository root:

```bash
python scripts/summarize_paper_tables.py uniref50
```
