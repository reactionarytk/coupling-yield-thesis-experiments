"""Existing backup format with Windows atomic no-replace installation."""
import sys
from pathlib import Path
import os
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
import backup_private_experiment as backup
if os.name == 'nt':
    # Windows rename refuses an existing destination, unlike POSIX rename.
    backup.os = SimpleNamespace(link=os.rename,fdopen=os.fdopen,close=os.close)
if __name__=='__main__':
    backup.main()
