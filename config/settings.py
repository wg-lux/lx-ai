import os

settings_module = os.getenv(
    "DJANGO_SETTINGS_MODULE",
    "lx_ai.settings.settings_dev",
)

if settings_module.endswith("settings_prod"):
    from lx_ai.settings.settings_prod import *  # noqa: F403
else:
    from lx_ai.settings.settings_dev import *  # noqa: F403
