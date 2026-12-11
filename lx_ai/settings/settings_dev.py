import os

from .settings_base import *  # noqa: F403,F401

# need to export
"""
export DJANGO_SETTINGS_MODULE=lx_ai.settings.settings_dev
export DB_BACKEND=postgresql
export DJANGO_DB_ENGINE=django.db.backends.postgresql
export DEV_DB_ENGINE=django.db.backends.postgresql

export DEV_DB_NAME=endoregDbLocal
export DEV_DB_USER=endoregDbLocal
export DEV_DB_HOST=localhost
export DEV_DB_PORT=5432

export DEV_DB_PASSWORD_FILE=/etc/secrets/vault/SCRT_local_password_maintenance_password
export DJANGO_DB_PASSWORD_FILE="$DEV_DB_PASSWORD_FILE"
export DEV_DB_PASSWORD="$(cat "$DEV_DB_PASSWORD_FILE")"

pg_isready -h localhost -p 5432

python manage.py check

python -u lx_ai/run_training.py 2>&1 | tee training_postgres.log



"""


DEBUG = True
ALLOWED_HOSTS = ["*"]
# Allow validated local plaintext media during development.
# Encrypted artifacts still require the real master key.
LX_AI_ALLOW_PLAINTEXT_DEV_MEDIA = True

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
