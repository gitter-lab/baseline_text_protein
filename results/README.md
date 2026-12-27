# Results

The two benchmarks are kept completely separate:

- `mol_instructions/per_sample.jsonl` and `mol_instructions/summary.csv`
- `cameo/per_sample.jsonl` and `cameo/summary.csv`

Natural reference sequences and instruction text are not included.

Each row has this compact shape:

```json
{
  "sample_id": 0,
  "reference": {"length": 100, "protrek": 20.0, "plddt": 85.0},
  "top1": {"sequence": "...", "protrek": 19.0, "plddt": 84.0},
  "prodva": {"sequence": "..."},
  "pinal_k50": {"sequence": "..."},
  "esm2_oracle": {"sequence": "..."},
  "mcmc": {"sequence": "..."}
}
```

The main benchmark files report ProTrek and pLDDT. Missing values are `null`.
In `summary.csv`, each `*_n` counts available scores; averages exclude missing
values. Standard deviations across all summary tables are population standard
deviations (`ddof=0`). A count of 0 means no scores are available for that metric.

CAMEO ESM-2 infill truncates inputs longer than 1,022 residues and has
ESMFold2-Fast pLDDT scores for all 507 sequences. While `cameo/summary.csv`
aggregates all 507 scored sequences (mean pLDDT 81.28), Table 2 in the paper
reports ESM-2 infill pLDDT on the 498-query subset where Top-1 retrieval and
MCMC also have valid pLDDT predictions (mean 81.53, median 84.82, std 11.44,
>=70%: 84.14%, >=90%: 23.69%).

Additional analyses for Mol-Instructions are in:

- [training_overlap](mol_instructions/training_overlap/): the 1,141-sample
  subset with training sequence identity below 50% (Table 3).
- [retrieval_quartiles](mol_instructions/retrieval_quartiles/): scores by
  retrieval difficulty (Table 4).
- [uniref50](mol_instructions/uniref50/): sequence identity and search coverage
  (Table 5).

Each includes `per_sample.csv` and `summary.csv`. See the directory READMEs
for subset definitions and filtering details.
