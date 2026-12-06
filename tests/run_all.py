"""Runs every test.   Usage:  py -m tests.run_all"""
import time
import traceback

from tests import (test_backtest_sim, test_fixes, test_fred_and_failures, test_gas, test_performance,
                   test_pipeline, test_safety, test_shadow, test_v7)


def main():
    passed, failed = 0, []
    for mod in (test_pipeline, test_safety, test_backtest_sim, test_fixes, test_performance, test_shadow,
                test_fred_and_failures, test_v7, test_gas):
        for name, fn in list(vars(mod).items()):
            if name.startswith("test_") and callable(fn):
                t0 = time.time()
                try:
                    fn()
                    passed += 1
                    print(f"PASS {mod.__name__.split('.')[-1]}.{name}  ({time.time() - t0:.1f}s)")
                except Exception:
                    failed.append(name)
                    print(f"FAIL {mod.__name__.split('.')[-1]}.{name}")
                    traceback.print_exc()
    print(f"\n{passed} passed, {len(failed)} failed" + (": " + ", ".join(failed) if failed else ""))


if __name__ == "__main__":
    main()
