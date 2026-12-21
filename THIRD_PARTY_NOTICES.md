# Third-party notices

## PyOmniTS

The HyperIMTS and t-PatchGNN implementations in this repository are adapted from PyOmniTS
(https://github.com/Ladbaby/PyOmniTS, commit 50a8b59bf922ff931275e5594538a865d7e9cb42):

- `benchmarks/hmp2_pretrain_v1/hyperimts_port.py`: HyperIMTS (Li et al., ICML 2025), ported from
  `models/HyperIMTS.py`; the changes relative to the source are listed in the module docstring.
- `benchmarks/tpatchgnn_pilot_v1/models.py`: t-PatchGNN (Zhang et al., ICML 2024), adapted from `models/tPatchGNN.py`;
  the adaptations are listed in the module docstring.
- `benchmarks/unified_abc_v1_frozen/models.py`: t-PatchGNN encoder with a cohort-specific patch width, built from the
  components above.

PyOmniTS is distributed under the following license:

```
MIT License

Copyright (c) 2025 Ladbaby

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
