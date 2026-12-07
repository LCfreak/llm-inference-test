# Data

`parallel_6lang.csv` is a joined subset of **FLORES-200** (dev + devtest): 2,009
sentences, each aligned across six languages.

| Column | Language | FLORES code |
|---|---|---|
| `english` | English | `eng_Latn` |
| `nepali` | Nepali | `npi_Deva` |
| `hindi` | Hindi | `hin_Deva` |
| `bengali` | Bengali | `ben_Beng` |
| `tamil` | Tamil | `tam_Taml` |
| `amharic` | Amharic | `amh_Ethi` |

Rows are ordered so that a document of `n` consecutive sentences starts at row
`doc * n`. The study uses `n = 10`, giving 60 documents of 600 sentences per
language.

## Provenance

Built by `src/make_data.py` from the official FLORES-200 release. Rows missing any
of the six columns are dropped, which is why the count is 2,009 rather than the
full 1,012 + 997 before alignment. The raw per-language downloads are not
committed (`data/flores200/raw/` is gitignored); only the joined, aligned table is.

## License

FLORES-200 is distributed by Meta AI Research under CC BY-SA 4.0. This derived
table inherits that license. Cite:

- Goyal et al. (2022), *The FLORES-200 Evaluation Benchmark for Multilingual
  Machine Translation*.
- Costa-jussà et al. (2022), *No Language Left Behind*.
