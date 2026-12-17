"""Run of 2026-12-02 for ms-s00 set04: noise + site RFI + m1 mask, no FRBs, 65 min (campaign_20261202.py's steps).

    setsid nohup ~/venv-frb/bin/python campaign_20261202_set04.py > <camp>/campaign.out 2>&1 &
"""

from pathlib import Path

import campaign_20261202 as c

c.PERIOD_US = 208621          # measured on set03 of 2026-12-02 (273.24 ms per minichunk with 208795)
c.CAMP = Path.home() / "frb_tests" / "campanas" / "2026-12-02_ruido_rfi_m1_65min"
c.RUNS = [("1_solo_ruido_rfi_m1_65min", "2026-12-02_x00_set04",
           ["--variant", "rfi", "--noise-only", "--frames", "14290"], ["run_info.yaml"])]

if __name__ == "__main__":
    c.main()
