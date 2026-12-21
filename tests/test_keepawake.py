import subprocess
import sys
import time

import pytest

from kugiri import keepawake


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_waits_for_the_process_and_reports_a_missing_one():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
    t = time.perf_counter()
    assert keepawake.wait_for_process(p.pid)
    assert time.perf_counter() - t > 0.5
    assert keepawake.main(["--pid", "999999"]) == 1
