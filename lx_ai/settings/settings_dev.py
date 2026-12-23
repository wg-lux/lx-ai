import os

from .settings_base import *  # noqa: F403,F401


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
