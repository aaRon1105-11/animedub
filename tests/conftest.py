"""Test-wide setup.

Tests that run a stage (separate, asr, speakers) take the GPU lock. With the
real lock file in work/, a test run would queue behind a real dub job, and a
real job would wait on the tests. Point the lock at a private temp file
before any animedub module is imported (gpulock reads it at import time)."""
import os
import tempfile

os.environ.setdefault("ANIMEDUB_GPU_LOCK", os.path.join(tempfile.mkdtemp(prefix="animedub-test-"), "gpu.lock"))
