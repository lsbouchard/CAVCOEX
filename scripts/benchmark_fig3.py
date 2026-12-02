"""Independent same-observable literature comparisons for Fig. 3; no simulations.

python scripts/benchmark_fig3.py
Optional exact re-extraction of Wang et al. from the public NSF publisher PDF:
python scripts/benchmark_fig3.py --wang-pdf /path/to/10565171.pdf --pdftocairo /path/to/pdftocairo
"""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'published_void_benchmark.json'
RADII = [.50,.60,.70,.75,.80,.85,.90,.95,.975,.99,1.]
# Measured directly from PDF vector ticks, in page pt, y increasing down;
# x at R/sigma=0,1.5 and y at log10(E)=0,-20.
X0, X15, Y0, YM20 = 461.90625,541.61328,544.77734,620.71094
def eta_from_run(pattern):
    with np.load(sorted((ROOT/'data').glob(pattern))[0], allow_pickle=False) as d:
        return float(d['rho'])*np.pi/6
ETAF, ETAS = eta_from_run('void_fluid_N500_*.npz'), eta_from_run('void_solid_N500_*.npz')
HS = [[.480,.65443,2.80728,6.14140,5.36583],
      [.490,.67473,2.90778,6.58217,5.79039],
      [.500,.69285,3.05778,6.87840,6.43386]]

def curves(pdf, tool):
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()=='5ae0bce31462eb07977238ea3e081eb0da74ac8a2ca047c7a2ef2b305bb0c844'
    with tempfile.TemporaryDirectory() as td:
        svg=Path(td)/'fig12.svg'
        subprocess.run([tool,'-f','15','-l','15','-svg',str(pdf),str(svg)],check=True)
        tree=ET.parse(svg)
    out={}
    for el in tree.iter():
        eta={'rgb(100%, 0%, 0%)':'0.54','rgb(0%, 0%, 100%)':'0.55'}.get(el.get('stroke'))
        d=el.get('d','')
        if not eta or len(d)<350 or not el.get('transform','').startswith('matrix(1, 0, 0, -1, 462.'):continue
        assert eta not in out
        tx,ty=[float(x) for x in el.get('transform')[7:-1].split(',')[-2:]]
        tokens=iter(d.split()); xy=[]
        for cmd in tokens:
            assert cmd in ('M','L','C')
            vals=np.array([float(next(tokens)) for _ in range(6 if cmd=='C' else 2)]).reshape(-1,2)
            if cmd=='C':
                t=np.linspace(0.,1.,201)[1:,None];a=xy[-1];b,c,e=vals
                xy.extend((1-t)**3*a+3*t*(1-t)**2*b+3*t**2*(1-t)*c+t**3*e)
            else:xy.append(vals[0])
        x,y=np.array(xy).T
        r=(x+tx-X0)*1.5/(X15-X0)
        w=(ty-y-Y0)*(20*np.log(10)/(YM20-Y0))
        assert np.all(np.diff(r)>=0) and r[0]<.50 and r[-1]>=1.
        out[eta]=np.interp(RADII,r,w).round(5).tolist()
    assert set(out)=={'0.54','0.55'}
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wang-pdf',type=Path);ap.add_argument('--pdftocairo',default='pdftocairo')
    ap.add_argument('--save-digitization',action='store_true');args=ap.parse_args()
    if args.wang_pdf:
        wang=curves(args.wang_pdf,args.pdftocairo)
        if args.save_digitization:
            with SOURCE.open('x') as f:json.dump({'R_sigma':RADII,'Wang_Fig12b_betaW':wang},f,indent=2)
        else:assert wang==json.loads(SOURCE.read_text())['Wang_Fig12b_betaW']
    else:
        saved=json.loads(SOURCE.read_text());assert saved['R_sigma']==RADII
        wang=saved['Wang_Fig12b_betaW']
    # The phase works come from the current Fig. 3 summary, not a second fit.
    with (ROOT/'data'/'hs_phase_preference.csv').open() as f: data=list(csv.DictReader(f))
    radii=np.array([float(v['R_over_sigma']) for v in data]);assert np.all(np.diff(radii)>0)
    wf,ws=[np.interp(RADII,radii,[-float(v[k]) for v in data]) for k in ('ln_p_fluid','ln_p_crystal')]
    q=2*np.array(RADII)-1
    col=[np.polynomial.polynomial.polyval(q,line[1:]) for line in HS];lo,hi=HS[1][0],HS[2][0]
    hf=col[1]+(ETAF-lo)/(hi-lo)*(col[2]-col[1])
    wc=np.array(wang['0.54'])+(ETAS-.54)/.01*(np.array(wang['0.55'])-wang['0.54'])
    print('R   Wf(this) Wf(.490) Wf(.500) Wf(interp)   Ws(this) Ws(.54) Ws(.55) Ws(interp)')
    for vals in zip(RADII,wf,col[1],col[2],hf,ws,wang['0.54'],wang['0.55'],wc):print(' '.join(f'{v:8.3f}' for v in vals))
    print('packing fractions:',ETAF,ETAS)
    q_free = 1-ETAS/(np.pi/np.sqrt(18))
    print('Wang Eq.16 excess chemical potential at our crystal packing (kBT):',
          -3*np.log(q_free) + 3/q_free)
    off=ws-wc
    print('Work discrepancies (this minus interpolated crystal), and after subtracting the endpoint discrepancy:')
    for i in range(len(RADII)):print(f'{RADII[i]:.3f}  {off[i]:+.3f}  {off[i]-off[-1]:+.3f}')
    # Compare linear interpolation to local 3-point fit, only for fluid.
    hf3=np.polynomial.polynomial.polyval(ETAF,np.polynomial.polynomial.polyfit([row[0] for row in HS],col,2))
    print('max difference between 2- and 3-density interpolation of fluid work:',np.max(abs(hf-hf3)))
    print('plotted linewidth half-width in work (ordinate alone):',.515/2*20*np.log(10)/(YM20-Y0))

if __name__=='__main__':main()
