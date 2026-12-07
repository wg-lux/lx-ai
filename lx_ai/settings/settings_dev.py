import os

from .settings_base import *  # noqa: F403,F401

# need to export
"""
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_dev
export DEV_DB_ENGINE=django.db.backends.postgresql
export DEV_DB_NAME=endoregDbLocal
export DEV_DB_USER=endoregDbLocal
export DEV_DB_HOST=127.0.0.1
export DEV_DB_PORT=5432
"""


DEBUG = True
ALLOWED_HOSTS = ["*"]

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.environ["DEV_DB_NAME"],
        "USER": os.environ["DEV_DB_USER"],
        "PASSWORD": os.environ["DEV_DB_PASSWORD"],
        "HOST": os.getenv("DEV_DB_HOST", "127.0.0.1"),
        "PORT": os.getenv("DEV_DB_PORT", "5432"),
        "CONN_MAX_AGE": 0,
        "OPTIONS": {
            "connect_timeout": 5,
        },
    }
}


"""
DEBUG = True
ALLOWED_HOSTS = ["*"]

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": os.getenv("SQLITE_DB_PATH", str(BASE_DIR / "dev_db.sqlite")),  # noqa: F405
    }
}
"""
