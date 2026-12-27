"""Points logging at a throwaway directory before any module under test is
imported (loggers attach their file handler on first use, at import time),
so the warnings tests trigger on purpose never land in the real
`logs/search_api.log`, where they would read as real failures.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_TEST_LOG_DIR = tempfile.mkdtemp(prefix="search_api-test-logs-")
os.environ["SEARCH_API_LOG_DIR"] = _TEST_LOG_DIR
atexit.register(shutil.rmtree, _TEST_LOG_DIR, ignore_errors=True)
