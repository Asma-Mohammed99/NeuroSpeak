"""
Create a small subset of epochs and matching events for sample_data.
Usage: python scripts/create_demo_subset.py <source_fif> <source_dat> <out_fif> <out_dat>
"""
import sys
from pathlib import Path
import mne
import numpy as np
import pandas as pd


def main(argv):
    if len(argv) < 4:
        print("Usage: create_demo_subset.py <source_fif> <source_dat> <out_fif> <out_dat>")
        return 1
    src_fif, src_dat, out_fif, out_dat = map(Path, argv[:4])
    epochs = mne.read_epochs(src_fif, preload=False, verbose='ERROR')
    # choose first 8 epochs only
    subset = epochs[:8].copy()
    subset.save(out_fif, overwrite=True)
    events = pd.read_pickle(src_dat)
    subset_events = events[:8]
    subset_events.to_pickle(out_dat)
    print('Wrote', out_fif, out_dat)
    return 0

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
