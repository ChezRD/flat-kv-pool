# Third-Party Benchmark Prompt Licenses & Notices

`prompts/prompts_50.json` contains **selected and reformatted excerpts** from third-party public benchmarks (the first 20 GSM8K test items, first 15 HumanEval tasks, and first 15 ARC-Challenge test items, wrapped into JSON prompt records with added task instructions, `FINAL_ANSWER:` formatting directives, and domain/source labels) and is **excluded** from the repository's root `LICENSE` (MITNC-1.1). Because this single combined file includes adapted CC-BY-SA-4.0 ARC-Challenge items alongside MIT-licensed GSM8K and HumanEval items (MIT is one-way compatible into CC-BY-SA-4.0), **the combined file `prompts/prompts_50.json` as a whole is redistributed under CC-BY-SA-4.0**, while the individual upstream GSM8K and HumanEval datasets remain MIT-licensed (see `datasets_manifest.json` for exact source URLs and SHA-256 digests).

Long-context reference texts (`Moby-Dick` #2701, `Pride and Prejudice` #1342, `Frankenstein` #84) are not redistributed in this repository; `scripts/run_benchmark.py` downloads them directly from Project Gutenberg (Public Domain) and verifies their SHA-256 digests against `datasets_manifest.json`.

---

## 1. HumanEval (`code_humaneval`, 15 items) — `openai/human-eval`

Source: https://github.com/openai/human-eval (`data/HumanEval.jsonl.gz`)

```text
The MIT License

Copyright (c) OpenAI (https://openai.com)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

---

## 2. GSM8K (`math_gsm8k`, 20 items) — `openai/grade-school-math`

Source: https://github.com/openai/grade-school-math (`grade_school_math/data/test.jsonl`)

```text
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

---

## 3. ARC-Challenge (`science_arc`, 15 items) — `allenai/ai2_arc`

Source: https://huggingface.co/datasets/allenai/ai2_arc (`ARC-Challenge`, `test` split, Allen Institute for AI)
License: **Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)**
Full license text: https://creativecommons.org/licenses/by-sa/4.0/legalcode

**Modifications indicated (per CC-BY-SA-4.0 Section 3(a)(1)(B)):** From the upstream `ARC-Challenge` test split, we selected the first 15 items (`arc_00`–`arc_14`), reformatted each question and choice list into a single prompt string with an added multiple-choice instruction prefix (`Choose the single best answer...`) and output-format directive (`FINAL_ANSWER:`), and attached benchmark metadata labels (`id`, `domain`, `source`, `license`, `expected`). These adapted ARC-Challenge items are redistributed under **CC-BY-SA-4.0** with attribution to the Allen Institute for AI (`allenai/ai2_arc`) and are explicitly excluded from the repository's root MITNC-1.1 license.
