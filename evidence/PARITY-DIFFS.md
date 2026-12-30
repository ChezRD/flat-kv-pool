# Exhaustive Part B Output-Parity Diff Audit

Generated deterministically from [`evidence/paper-bench.json`](paper-bench.json). Accounts for **every** prompt where `reply_sha256` differed between arms (`36/50` on `stock-128k` vs `flat-128k-reinvest`; `38/50` on `live-256k-q4` vs `flat-256k-q8q4`), alongside exact token lengths, first differing character offset, and automated grader outputs.

> **Scope Note:** All `grade_flip` and `both_fail` replies were inspected by eye in full (`README.md` Section 4.3). For `both_pass` replies (`30` at 128K, `32` at 256K), automated grading confirms identical expected numeric answers (GSM8K), choice labels (ARC-Challenge), or unit-test exits (HumanEval); prose style/verbosity differences within `both_pass` replies were not manually scored for stylistic preference.

## 1. `stock-128k` vs `flat-128k-reinvest`

- **Exact byte-for-byte matches:** `14/50`
- **Differing replies accounted for:** `36/50` (`30` `BOTH_PASS`, `2` `BOTH_FAIL`, `4` `FLIP`)

| Prompt ID | Domain | Outcome | Pred Tokens (`A -> B`) | First Diff Char | `stock-128k` Grader | `flat-128k-reinvest` Grader |
|---|---|---|---:|---:|---|---|
| `gsm8k_00` | `math_gsm8k` | **BOTH_PASS** | `93 -> 84` | `96` | `got=18 (exp=18)` | `got=18 (exp=18)` |
| `gsm8k_01` | `math_gsm8k` | **BOTH_PASS** | `168 -> 158` | `0` | `got=3 (exp=3)` | `got=3 (exp=3)` |
| `gsm8k_02` | `math_gsm8k` | **BOTH_PASS** | `236 -> 243` | `2` | `got=70000 (exp=70000)` | `got=70000 (exp=70000)` |
| `gsm8k_03` | `math_gsm8k` | **BOTH_PASS** | `122 -> 124` | `220` | `got=540 (exp=540)` | `got=540 (exp=540)` |
| `gsm8k_04` | `math_gsm8k` | **BOTH_PASS** | `95 -> 101` | `53` | `got=20 (exp=20)` | `got=20 (exp=20)` |
| `gsm8k_05` | `math_gsm8k` | **BOTH_PASS** | `214 -> 343` | `0` | `got=64 (exp=64)` | `got=64 (exp=64)` |
| `gsm8k_06` | `math_gsm8k` | **BOTH_PASS** | `161 -> 157` | `0` | `got=260 (exp=260)` | `got=260 (exp=260)` |
| `gsm8k_07` | `math_gsm8k` | **BOTH_PASS** | `181 -> 182` | `427` | `got=160 (exp=160)` | `got=160 (exp=160)` |
| `gsm8k_08` | `math_gsm8k` | **FLIP** | `477 -> 512` | `33` | `got=45 (exp=45)` | `got=4 (exp=45)` |
| `gsm8k_09` | `math_gsm8k` | **BOTH_PASS** | `294 -> 187` | `0` | `got=460 (exp=460)` | `got=460 (exp=460)` |
| `gsm8k_10` | `math_gsm8k` | **BOTH_PASS** | `288 -> 141` | `0` | `got=366 (exp=366)` | `got=366 (exp=366)` |
| `gsm8k_12` | `math_gsm8k` | **BOTH_PASS** | `179 -> 84` | `7` | `got=13 (exp=13)` | `got=13 (exp=13)` |
| `gsm8k_13` | `math_gsm8k` | **BOTH_PASS** | `254 -> 297` | `0` | `got=18 (exp=18)` | `got=18 (exp=18)` |
| `gsm8k_14` | `math_gsm8k` | **BOTH_PASS** | `188 -> 296` | `2` | `got=60 (exp=60)` | `got=60 (exp=60)` |
| `gsm8k_15` | `math_gsm8k` | **BOTH_PASS** | `192 -> 179` | `70` | `got=125 (exp=125)` | `got=125 (exp=125)` |
| `gsm8k_16` | `math_gsm8k` | **BOTH_PASS** | `144 -> 252` | `10` | `got=230 (exp=230)` | `got=230 (exp=230)` |
| `gsm8k_18` | `math_gsm8k` | **BOTH_PASS** | `112 -> 112` | `89` | `got=7 (exp=7)` | `got=7 (exp=7)` |
| `gsm8k_19` | `math_gsm8k` | **BOTH_PASS** | `418 -> 254` | `0` | `got=6 (exp=6)` | `got=6 (exp=6)` |
| `humaneval_01` | `code_humaneval` | **BOTH_PASS** | `213 -> 212` | `520` | `exit=0` | `exit=0` |
| `humaneval_06` | `code_humaneval` | **BOTH_PASS** | `214 -> 214` | `583` | `exit=0` | `exit=0` |
| `humaneval_09` | `code_humaneval` | **FLIP** | `150 -> 152` | `332` | `exit=1` | `exit=0` |
| `humaneval_10` | `code_humaneval` | **BOTH_FAIL** | `178 -> 176` | `655` | `exit=1` | `exit=1` |
| `arc_00` | `science_arc` | **BOTH_PASS** | `173 -> 177` | `107` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_01` | `science_arc` | **BOTH_PASS** | `114 -> 120` | `101` | `got=B (exp=B)` | `got=B (exp=B)` |
| `arc_02` | `science_arc` | **BOTH_PASS** | `147 -> 180` | `4` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_03` | `science_arc` | **BOTH_PASS** | `213 -> 224` | `99` | `got=D (exp=D)` | `got=D (exp=D)` |
| `arc_04` | `science_arc` | **BOTH_FAIL** | `512 -> 512` | `72` | `got=None (exp=D)` | `got=None (exp=D)` |
| `arc_05` | `science_arc` | **FLIP** | `374 -> 512` | `194` | `got=B (exp=B)` | `got=None (exp=B)` |
| `arc_06` | `science_arc` | **BOTH_PASS** | `6 -> 241` | `0` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_07` | `science_arc` | **BOTH_PASS** | `394 -> 348` | `209` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_08` | `science_arc` | **BOTH_PASS** | `260 -> 278` | `185` | `got=B (exp=B)` | `got=B (exp=B)` |
| `arc_10` | `science_arc` | **BOTH_PASS** | `344 -> 343` | `154` | `got=B (exp=B)` | `got=B (exp=B)` |
| `arc_11` | `science_arc` | **FLIP** | `35 -> 204` | `0` | `got=A (exp=A)` | `got=C (exp=A)` |
| `arc_12` | `science_arc` | **BOTH_PASS** | `361 -> 434` | `59` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_13` | `science_arc` | **BOTH_PASS** | `189 -> 204` | `135` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_14` | `science_arc` | **BOTH_PASS** | `89 -> 90` | `77` | `got=C (exp=C)` | `got=C (exp=C)` |

## 2. `live-256k-q4` vs `flat-256k-q8q4`

- **Exact byte-for-byte matches:** `12/50`
- **Differing replies accounted for:** `38/50` (`32` `BOTH_PASS`, `1` `BOTH_FAIL`, `5` `FLIP`)

| Prompt ID | Domain | Outcome | Pred Tokens (`A -> B`) | First Diff Char | `live-256k-q4` Grader | `flat-256k-q8q4` Grader |
|---|---|---|---:|---:|---|---|
| `gsm8k_00` | `math_gsm8k` | **BOTH_PASS** | `88 -> 84` | `39` | `got=18 (exp=18)` | `got=18 (exp=18)` |
| `gsm8k_01` | `math_gsm8k` | **BOTH_PASS** | `151 -> 158` | `166` | `got=3 (exp=3)` | `got=3 (exp=3)` |
| `gsm8k_02` | `math_gsm8k` | **BOTH_PASS** | `221 -> 243` | `2` | `got=70000 (exp=70000)` | `got=70000 (exp=70000)` |
| `gsm8k_03` | `math_gsm8k` | **BOTH_PASS** | `122 -> 124` | `220` | `got=540 (exp=540)` | `got=540 (exp=540)` |
| `gsm8k_04` | `math_gsm8k` | **BOTH_PASS** | `97 -> 101` | `13` | `got=20 (exp=20)` | `got=20 (exp=20)` |
| `gsm8k_05` | `math_gsm8k` | **BOTH_PASS** | `303 -> 343` | `34` | `got=64 (exp=64)` | `got=64 (exp=64)` |
| `gsm8k_06` | `math_gsm8k` | **BOTH_PASS** | `143 -> 157` | `28` | `got=260 (exp=260)` | `got=260 (exp=260)` |
| `gsm8k_07` | `math_gsm8k` | **BOTH_PASS** | `200 -> 182` | `0` | `got=160 (exp=160)` | `got=160 (exp=160)` |
| `gsm8k_08` | `math_gsm8k` | **FLIP** | `246 -> 512` | `0` | `got=45 (exp=45)` | `got=4 (exp=45)` |
| `gsm8k_09` | `math_gsm8k` | **BOTH_PASS** | `113 -> 187` | `0` | `got=460 (exp=460)` | `got=460 (exp=460)` |
| `gsm8k_10` | `math_gsm8k` | **BOTH_PASS** | `195 -> 141` | `0` | `got=366 (exp=366)` | `got=366 (exp=366)` |
| `gsm8k_11` | `math_gsm8k` | **BOTH_PASS** | `179 -> 267` | `0` | `got=694 (exp=694)` | `got=694 (exp=694)` |
| `gsm8k_12` | `math_gsm8k` | **BOTH_PASS** | `210 -> 84` | `7` | `got=13 (exp=13)` | `got=13 (exp=13)` |
| `gsm8k_13` | `math_gsm8k` | **BOTH_PASS** | `349 -> 297` | `0` | `got=18 (exp=18)` | `got=18 (exp=18)` |
| `gsm8k_14` | `math_gsm8k` | **BOTH_PASS** | `211 -> 296` | `13` | `got=60 (exp=60)` | `got=60 (exp=60)` |
| `gsm8k_15` | `math_gsm8k` | **BOTH_PASS** | `192 -> 179` | `70` | `got=125 (exp=125)` | `got=125 (exp=125)` |
| `gsm8k_16` | `math_gsm8k` | **BOTH_PASS** | `208 -> 252` | `0` | `got=230 (exp=230)` | `got=230 (exp=230)` |
| `gsm8k_17` | `math_gsm8k` | **BOTH_PASS** | `158 -> 127` | `25` | `got=57500 (exp=57500)` | `got=57500 (exp=57500)` |
| `gsm8k_18` | `math_gsm8k` | **BOTH_PASS** | `100 -> 112` | `36` | `got=7 (exp=7)` | `got=7 (exp=7)` |
| `gsm8k_19` | `math_gsm8k` | **BOTH_PASS** | `435 -> 254` | `0` | `got=6 (exp=6)` | `got=6 (exp=6)` |
| `humaneval_08` | `code_humaneval` | **BOTH_PASS** | `157 -> 157` | `421` | `exit=0` | `exit=0` |
| `humaneval_09` | `code_humaneval` | **FLIP** | `150 -> 152` | `332` | `exit=1` | `exit=0` |
| `humaneval_10` | `code_humaneval` | **BOTH_FAIL** | `175 -> 176` | `644` | `exit=1` | `exit=1` |
| `arc_00` | `science_arc` | **BOTH_PASS** | `410 -> 177` | `1` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_01` | `science_arc` | **BOTH_PASS** | `117 -> 120` | `101` | `got=B (exp=B)` | `got=B (exp=B)` |
| `arc_02` | `science_arc` | **BOTH_PASS** | `177 -> 180` | `172` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_03` | `science_arc` | **BOTH_PASS** | `6 -> 224` | `0` | `got=D (exp=D)` | `got=D (exp=D)` |
| `arc_04` | `science_arc` | **FLIP** | `354 -> 512` | `0` | `got=D (exp=D)` | `got=None (exp=D)` |
| `arc_05` | `science_arc` | **FLIP** | `13 -> 512` | `0` | `got=B (exp=B)` | `got=None (exp=B)` |
| `arc_06` | `science_arc` | **BOTH_PASS** | `6 -> 241` | `0` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_07` | `science_arc` | **BOTH_PASS** | `52 -> 348` | `0` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_08` | `science_arc` | **BOTH_PASS** | `413 -> 278` | `0` | `got=B (exp=B)` | `got=B (exp=B)` |
| `arc_09` | `science_arc` | **BOTH_PASS** | `9 -> 6` | `15` | `got=A (exp=A)` | `got=A (exp=A)` |
| `arc_10` | `science_arc` | **BOTH_PASS** | `339 -> 343` | `154` | `got=B (exp=B)` | `got=B (exp=B)` |
| `arc_11` | `science_arc` | **FLIP** | `230 -> 204` | `0` | `got=A (exp=A)` | `got=C (exp=A)` |
| `arc_12` | `science_arc` | **BOTH_PASS** | `290 -> 434` | `59` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_13` | `science_arc` | **BOTH_PASS** | `199 -> 204` | `0` | `got=C (exp=C)` | `got=C (exp=C)` |
| `arc_14` | `science_arc` | **BOTH_PASS** | `88 -> 90` | `79` | `got=C (exp=C)` | `got=C (exp=C)` |
