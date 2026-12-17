"""Recreate a pinned copy of Miguel's code/data without changing working branch."""
from pathlib import Path
import io
import json
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
COMMIT='fc64a28ae3a57ca5c6fe1a407b31a55e71f56131'
SNAP=ROOT/'research/miguel_snapshot'

def main():
    SNAP.mkdir(parents=True,exist_ok=True)
    archive=subprocess.check_output(['git','archive',COMMIT],cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as t:
        t.extractall(SNAP,filter='data')
    raw=SNAP/'data/raw';raw.mkdir(parents=True,exist_ok=True)
    z=raw/'full-wiki-logs.zip'
    if not z.exists():
        subprocess.run(['curl','-fL','--max-time','120',
            'https://collusion.wiki/explorer/download/full-wiki-logs.zip','-o',str(z)],check=True)
    subprocess.run([sys.executable,str(SNAP/'scripts/download_data.py')],check=True)
    sys.path.insert(0,str(SNAP/'src'))
    from peerinf.answers import load_saves
    s=load_saves(raw,SNAP/'data/processed/saves.parquet')
    out=ROOT/'research/outputs';out.mkdir(exist_ok=True)
    (out/'provenance.json').write_text(json.dumps(dict(source_commit=COMMIT,raw_url=
        'https://collusion.wiki/explorer/download/full-wiki-logs.zip',
        checksum_validation='all five files passed pinned downloader',save_rows=len(s),
        analysis_date='2026-11-16',new_paid_llm_calls=0,
        annotations='Miguel cached LLM outputs; no new human validation claimed'),indent=2)+'\n')
    print(f'Prepared {len(s):,} saves from {COMMIT}')

if __name__=='__main__':main()
