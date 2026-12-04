"""Assemble a vendor-free internal review package and compile from the sources in its ZIP."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile
import fitz

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent
ROOT=ROUND.parent
REVIEW=ROUND/'review'
NAME='SPX_Round04_review_and_replication.zip'

def selected():
    files=[ROOT/'LICENSE',ROOT/'requirements.txt',ROOT/'results/e1_exact_laws.json',ROOT/'results/e4_benchmarks.json']
    files+=list((ROOT/'src').glob('*.py'))
    files+=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))
    files+=list((HERE/'outputs').glob('*.json'))+list((HERE/'outputs').glob('*.csv'))+list((HERE/'outputs').glob('*.npz'))
    files+=[p for p in (ROUND/'paper_draft').rglob('*') if p.is_file() and p.suffix.lower() in {'.tex','.pdf','.json','.bib','.txt'}]
    files.extend([ROUND/'START_HERE.md',ROUND/'PACKAGE_MAP.md'])
    return sorted(set(files))

def build(entry,cwd):
    cmd=['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-file-line-error',entry+'.tex']
    cp=subprocess.run(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if cp.returncode:
        print(cp.stdout.decode(errors='replace')[-4000:])
        raise RuntimeError(entry)
    log=(cwd/(entry+'.log')).read_text(encoding='utf-8',errors='replace')
    errors=[line for line in log.splitlines() if 'undefined references' in line or re.search(r'(Reference|Citation) .+ undefined',line)]
    if errors: raise RuntimeError(errors[:6])
    pdf=cwd/(entry+'.pdf')
    with fitz.open(pdf) as doc:
        text=' '.join(p.get_text() for p in doc)
        assert len(doc)>1 and 'RoughCert' in text
        if entry!='supplement':
            assert '0.766' in text and '0.732' in text and '1,016' in text and 'Eslam Ahmed' in text
        return pdf,dict(pages=len(doc),unresolved_references=len(errors),overfull_boxes=log.count('Overfull '+chr(92)+'hbox'))

def main():
    REVIEW.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='spx-r04-') as tmp:
        tmp=Path(tmp); zpath=tmp/NAME
        with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
            for path in selected():
                z.write(path,path.relative_to(ROOT).as_posix())
        extraction=tmp/'rebuild'
        with zipfile.ZipFile(zpath) as z:
            assert z.testzip() is None
            assert not any('market_inputs/' in p for p in z.namelist())
            z.extractall(extraction)
        base=extraction/ROUND.name/'paper_draft'/'manuscript'
        for source in (base/'sections/05b_calibration.tex', extraction/ROUND.name/'calibration/outputs/market_pairs.csv'):
            assert source.is_file()
        checks={}
        with zipfile.ZipFile(zpath,'a',zipfile.ZIP_DEFLATED) as z:
            for entry,src in [('one_column',base),('two_columns',base),('supplement',base/'supplement')]:
                pdf,checks[entry]=build(entry,src)
                name='SPX_Round04_'+entry+'.pdf'
                shutil.copy2(pdf,REVIEW/name)
                z.write(pdf,'review/'+name)
        with zipfile.ZipFile(zpath) as z:
            files=z.namelist()
            manifest={name:hashlib.sha256(z.read(name)).hexdigest() for name in files}
            record=dict(build='clean extraction of the archived sources; TeX Live via latexmk',manuscripts=checks,sha256=manifest)
        with zipfile.ZipFile(zpath,'a',zipfile.ZIP_DEFLATED) as z:
            z.writestr('review/BUILD_AND_MANIFEST.json',json.dumps(record,indent=2))
        with zipfile.ZipFile(zpath) as z:
            assert z.testzip() is None
            for name,h in manifest.items():
                assert hashlib.sha256(z.read(name)).hexdigest()==h
        shutil.copy2(zpath,REVIEW/NAME)
        (REVIEW/'BUILD_AND_MANIFEST.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(checks,indent=2))
if __name__=='__main__':
    main()
