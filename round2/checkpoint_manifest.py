"""Hash completed checkpoints for checking off-box backup integrity."""
import hashlib
import json
from pathlib import Path

root=Path('/workspace/countdown-round2-20261108')
manifest={}
for marker in sorted((root/'runs').rglob('COMPLETE')):
    for path in sorted(marker.parent.iterdir()):
        if not path.is_file():continue
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
        manifest[str(path.relative_to(root))]={'bytes':path.stat().st_size,'sha256':digest.hexdigest()}
temporary=root/'checkpoint_manifest.json.tmp'
temporary.write_text(json.dumps(manifest,indent=2)+'\n')
temporary.replace(root/'checkpoint_manifest.json')
print('Hashed',len(manifest),'files from completed checkpoints')
