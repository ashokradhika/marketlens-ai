"""Checks your setup, then makes one very small real call to OpenRouter.

Run:  .venv\\Scripts\\python.exe check_setup.py
"""

import sys

from config.settings import ConfigurationError, load_settings
from models.schemas import StrictModel
from services.llm_service import (
    ask_structured,
    check_model_supports_structured_output,
    create_llm,
)


class ConnectionCheck(StrictModel):
    company: str
    is_ready: bool


def main() -> int:
    print(f"[OK]   Python {sys.version.split()[0]}")
    try:
        settings = load_settings()

        providers = settings.configured_search_providers()
        if providers:
            print(f"[OK]   Search keys found (not tested yet): {', '.join(providers)}")
        else:
            print("[INFO] No search keys yet. You need at least one for Phase 2.")

        _, model = settings.require_llm()
        check_model_supports_structured_output(model)
        print(f"[OK]   {model} exists and supports structured outputs")

        result = ask_structured(
            create_llm(settings),
            ConnectionCheck,
            system="You are testing a connection. Fill in the requested fields.",
            user="The company is Pioneer Electronics and the system is ready.",
        )
    except ConfigurationError as error:
        print(f"[FIX]  {error}")
        return 1
    except Exception as error:  # show a short message, not a long traceback
        print(f"[FAIL] OpenRouter check failed: {type(error).__name__}: {error}")
        return 1

    print(f"[OK]   Live OpenRouter call returned: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
