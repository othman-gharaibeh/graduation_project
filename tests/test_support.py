import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path


_SCRATCH_ROOT = Path(__file__).resolve().parent / ".test-runtime"


@contextmanager
def isolated_directory():
    directory = _SCRATCH_ROOT / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    try:
        yield directory
    finally:
        shutil.rmtree(directory)
        try:
            _SCRATCH_ROOT.rmdir()
        except OSError:
            pass
