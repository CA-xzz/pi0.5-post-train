#!/usr/bin/env python3
"""Offline IK/FK verification. Does not construct any robot/CAN interface."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
from piper_pi05.config import load_config
from piper_pi05.kinematics import PiperKinematics


def verify(samples=502):
    config = load_config()
    k = PiperKinematics(config['teleop'])
    sdk = C_PiperForwardKinematics(config['robot']['dh_is_offset'])
    rng = np.random.default_rng(42)
    limits = np.asarray(config['teleop']['joint_limits_rad'])
    sdk_errors, residuals, times, jumps, failures = [], [], [], [], []
    qs = np.vstack([np.zeros(6), [0., .3, -.3, 0., 0., 0.],
                    rng.uniform(limits[:, 0] + .01, limits[:, 1] - .01, (samples - 2, 6))])
    try:
        k.verify_sdk_model(config['robot']['dh_is_offset'])
        for index, q in enumerate(qs):
            flange = k.forward(q, flange=True)
            raw = np.asarray(sdk.CalFK(q.tolist())[-1])
            sr = Rotation.from_euler('xyz', raw[3:], degrees=True).as_matrix()
            sdk_errors.append([np.linalg.norm(flange[:3, 3] - raw[:3] * .001),
                               Rotation.from_matrix(sr @ flange[:3, :3].T).magnitude()])
            desired = k.forward(q)
            seed = np.clip(q + rng.uniform(-.005, .005, 6), limits[:, 0], limits[:, 1])
            start = time.perf_counter()
            solution = k.solve(desired, seed)
            times.append(time.perf_counter() - start)
            if solution is None:
                failures.append(index)
                continue
            actual = k.forward(solution)
            residuals.append([np.linalg.norm(actual[:3, 3] - desired[:3, 3]),
                              Rotation.from_matrix(actual[:3, :3] @ desired[:3, :3].T).magnitude()])
            jumps.append(np.max(abs(solution - seed)))
        report = {'solver': 'TRAC-IK 2.2.0', 'tcp': k.tip, 'samples': samples,
                  'physical_execution': False, 'ik_failures': failures,
                  'sdk_fk_error_max_m_rad': np.max(sdk_errors, axis=0).tolist(),
                  'ik_fk_error_max_m_rad': np.max(residuals, axis=0).tolist() if residuals else None,
                  'joint_step_max_rad': max(jumps) if jumps else None,
                  'ik_ms_p50_p99_max': (np.quantile(times, [.5, .99, 1]) * 1000).tolist()}
        report['valid'] = not failures and bool(np.all(np.max(sdk_errors, 0) < [.0005, .001]))
        return report
    finally:
        k.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=502)
    parser.add_argument('--output', default='reports/ik-verification.json')
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('--samples must be >= 2')
    report = verify(args.samples)
    text = json.dumps(report, indent=2)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + '\n')
    print(text)
    raise SystemExit(0 if report['valid'] else 1)
