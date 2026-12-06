import os
from pathlib import Path

# mini-swe-agent writes a global config dir and prints a banner at import time. Keep its config
# in the package's gitignored runs/ (the dev sandbox can't write the default user config dir).
os.environ.setdefault(
    'MSWEA_GLOBAL_CONFIG_DIR', str(Path(__file__).parents[3] / 'runs' / '.mswea')
)
os.environ.setdefault('MSWEA_SILENT_STARTUP', '1')
