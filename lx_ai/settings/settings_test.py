from __future__ import annotations

import os
from pathlib import Path
from tempfile import mkdtemp


# ============================================================
# ISOLATED TEST ENVIRONMENT
# ============================================================

TEST_ROOT = Path(mkdtemp(prefix="lx-ai-tests-")).resolve()

os.environ["DJANGO_ENV"] = "development"

os.environ["DB_BACKEND"] = "sqlite"

os.environ["DJANGO_DB_ENGINE"] = "django.db.backends.sqlite3"

os.environ["DJANGO_DB_NAME"] = ":memory:"
os.environ["DJANGO_DB_USER"] = ""
os.environ["DJANGO_DB_PASSWORD"] = ""
os.environ["DJANGO_DB_PASSWORD_FILE"] = ""

os.environ["DJANGO_DATA_DIR"] = str(TEST_ROOT / "data")

os.environ["DJANGO_CONF_DIR"] = str(TEST_ROOT / "conf")

os.environ["DJANGO_FRAME_DIR"] = str(TEST_ROOT / "data" / "frames")

os.environ["DATA_DIR"] = os.environ["DJANGO_DATA_DIR"]

os.environ["CONF_DIR"] = os.environ["DJANGO_CONF_DIR"]

os.environ["FRAME_DIR"] = os.environ["DJANGO_FRAME_DIR"]

os.environ["LX_RUNTIME_ROOT"] = str(TEST_ROOT / "data")


# ============================================================
# SHARED DJANGO CONFIGURATION
# ============================================================

from .settings_base import *  # noqa: E402,F403,F401


# ============================================================
# TEST DATABASE
# ============================================================

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
        "CONN_MAX_AGE": 0,
    }
}


# ============================================================
# TEST SECURITY CONFIGURATION
# ============================================================

DEBUG = False

SECRET_KEY = "lx-ai-isolated-test-only"

ALLOWED_HOSTS = ["localhost", "testserver"]

LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA = False


# ============================================================
# TEST STORAGE
# ============================================================

DATA_DIR = TEST_ROOT / "data"
CONF_DIR = TEST_ROOT / "conf"
FRAME_DIR = DATA_DIR / "frames"
MEDIA_ROOT = DATA_DIR / "storage"

for directory in (
    DATA_DIR,
    CONF_DIR,
    FRAME_DIR,
    MEDIA_ROOT,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# TEST SERVICES
# ============================================================

EMAIL_BACKEND = "django.core.mail.backends.locmem.EmailBackend"

CELERY_TASK_ALWAYS_EAGER = True
CELERY_TASK_EAGER_PROPAGATES = True

PASSWORD_HASHERS = [
    "django.contrib.auth.hashers.MD5PasswordHasher",
]


# ============================================================
# STARTUP DIAGNOSTICS
# ============================================================

print("\n\033[92m[TEST SETTINGS] Isolated Django test settings loaded\033[0m")

print("[TEST SETTINGS] Database: SQLite in-memory")

print(f"[TEST SETTINGS] Runtime root: {TEST_ROOT}")

print("[TEST SETTINGS] Development PostgreSQL is not selected")

print("[TEST SETTINGS] Plaintext development exception disabled")
