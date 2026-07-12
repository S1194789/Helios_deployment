# utils/profiler.py
"""
time measurement for pipeline
    from utils.profiler import PipelineProfiler
    profiler = PipelineProfiler()

    profiler.start('preprocess')
    ...
    profiler.end('preprocess')

    profiler.start('mosaic')
    ...
    profiler.end('mosaic')

    profiler.report()          # terminal report
    profiler.save_csv('log.csv')
"""

import time
import csv
from collections import defaultdict
from pathlib import Path


STAGES = ['preprocess', 'mosaic', 'detect', 'track', 'total']


class PipelineProfiler:

    def __init__(self):
        self._t0: dict     = {}
        self._records: list = []   # list of dict per ping
        self._current: dict = {}

    # ------------------------------------------------------------------ #
    # measure
    # ------------------------------------------------------------------ #

    def start(self, stage: str):
        self._t0[stage] = time.perf_counter()

    def end(self, stage: str) -> float:
        if stage not in self._t0:
            return 0.0
        elapsed = (time.perf_counter() - self._t0.pop(stage)) * 1000.0  # ms
        self._current[stage] = elapsed
        return elapsed

    def commit(self, iping: int):
        """한 핑의 측정값을 records에 저장"""
        row = {'iping': iping}
        row.update(self._current)
        self._records.append(row)
        self._current = {}

    # ------------------------------------------------------------------ #
    # terminal report
    # ------------------------------------------------------------------ #

    def report(self):
        if not self._records:
            print("[Profiler] No data recorded.")
            return

        print("\n" + "="*60)
        print("  PIPELINE PROFILING REPORT")
        print("="*60)
        print(f"  Total pings measured : {len(self._records)}")
        print(f"  {'Stage':<14} {'Mean(ms)':>9} {'Min(ms)':>9} {'Max(ms)':>9} {'Std':>8}")
        print("-"*60)

        for stage in STAGES:
            vals = [r[stage] for r in self._records if stage in r]
            if not vals:
                continue
            import numpy as np
            arr = np.array(vals)
            print(f"  {stage:<14} {arr.mean():>9.1f} {arr.min():>9.1f} {arr.max():>9.1f} {arr.std():>8.1f}")

        # Hz 추정
        total_vals = [r['total'] for r in self._records if 'total' in r]
        if total_vals:
            import numpy as np
            mean_total = np.mean(total_vals)
            print("-"*60)
            print(f"  Max theoretical Hz : {1000/mean_total:.2f} Hz  (1/mean_total)")
        print("="*60 + "\n")
        import sys
        sys.stdout.flush()

    # ------------------------------------------------------------------ #
    # CSV 
    # ------------------------------------------------------------------ #

    def save_csv(self, path: str = '/tmp/pipeline_profile.csv'):
        if not self._records:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ['iping'] + STAGES
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self._records)
        print(f"[Profiler] Saved → {path}")

    # ------------------------------------------------------------------ #
    # numpy array 
    # ------------------------------------------------------------------ #

    def get_arrays(self):
        import numpy as np
        out = {'iping': np.array([r['iping'] for r in self._records])}
        for stage in STAGES:
            out[stage] = np.array([r.get(stage, 0.0) for r in self._records])
        return out