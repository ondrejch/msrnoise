"""``python -m msrnoise.tfm ARTIFACT... --output-dir DIR``: the
check command (:func:`msrnoise.tfm.validate.main`). Exit 0 when nothing is
refused, 2 on any refusal or invalid invocation."""
import sys

from .validate import main

sys.exit(main())
