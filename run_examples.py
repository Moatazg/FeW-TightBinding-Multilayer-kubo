#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run two demo cases mirroring your notebooks:
- 3Fe + 3W (no E0 shift)
- 3Fe + 6W (with an example E0 shift)

Outputs (plots + CSVs) go to ./output/case_3Fe3W and ./output/case_3Fe6W
"""
import os
from multilayer_tb import demo_case

os.makedirs("output", exist_ok=True)

# Case A: 3Fe + 3W (default E0 = 0.0)
demo_case(["Fe","Fe","Fe","W","W","W"], outdir="output/case_3Fe3W", E0=0.0, nk_dos=24, nseg_bands=40)

# Case B: 3Fe + 6W with an example E0 shift (adjust as needed)
demo_case(["Fe","Fe","Fe","W","W","W","W","W","W"], outdir="output/case_3Fe6W", E0=0.2, nk_dos=24, nseg_bands=40)

print("Done. See ./output/case_3Fe3W and ./output/case_3Fe6W")
