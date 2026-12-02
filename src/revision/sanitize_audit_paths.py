"""Make the audit outputs portable: replace absolute local paths by paths
relative to the repository / raw-data folder before publishing them."""
import io
import os
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'results_revision')
audit = os.path.join(root, 'audit')

p = os.path.join(audit, 'audit_mri_files.csv')
s = io.open(p, encoding='utf-8').read()
s = re.sub(r'[A-Za-z]:/[^,\n]*?/extracted[\\/]', 'data/raw/mri/extracted/', s)
s = s.replace('\\', '/')
io.open(p, 'w', encoding='utf-8', newline='\n').write(s)

p = os.path.join(audit, 'audit_ecg.txt')
s = io.open(p, encoding='utf-8').read()
s = re.sub(r'wrote [^\n]*?ECG_TRIM\.csv', 'wrote data/datasets/ECG_TRIM.csv', s)
io.open(p, 'w', encoding='utf-8', newline='\n').write(s)

for dp, _, fs in os.walk(audit):
    for f in fs:
        t = io.open(os.path.join(dp, f), encoding='utf-8', errors='ignore').read()
        assert 'Users' not in t and 'AppData' not in t, f
print('sanitized')
