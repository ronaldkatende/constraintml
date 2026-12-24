"""Run public benchmarks sequentially on CPU, retain all outcomes and logs."""
import argparse, json, subprocess, sys, time, zipfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='public_results'); p.add_argument('--cache',default='data_cache'); p.add_argument('--threads',type=int,default=4); p.add_argument('--months',type=int,choices=[3,4,5,6],default=3); p.add_argument('--seeds',type=int,nargs='+',default=[7,19,43]); p.add_argument('--datasets',nargs='+',choices=['diamonds','covertype','taxi','power'],default=['diamonds','covertype','taxi','power']); p.add_argument('--full',action='store_true'); p.add_argument('--strong',action='store_true'); a=p.parse_args()
    root=Path(a.out); root.mkdir(parents=True,exist_ok=False); rows=[]
    for ds in a.datasets:
        for seed in a.seeds:
            name=f'{ds}_seed{seed}'; run=root/name; log=root/f'{name}.log'; cmd=[sys.executable,'-m','constraintml_frontier','benchmark','--dataset',ds,'--seed',str(seed),'--months',str(a.months),'--threads',str(a.threads),'--cache',a.cache,'--out',str(run)]
            if not a.full: cmd+=['--quick']
            if a.strong: cmd+=['--strong']
            print('RUN',name,flush=True); start=time.perf_counter()
            with log.open('w',encoding='utf-8') as f:
                f.write(json.dumps(cmd)+'\n'); f.flush(); code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
            row={'run':name,'returncode':code,'seconds':time.perf_counter()-start}
            if code==0:
                r=json.loads((run/'report.json').read_text()); row.update(decision=r['audit']['decision'],fixed_holdout_status=r['audit']['fixed_holdout_status'],reduced_configuration_found=r['reduced_configuration_found'],reference_risk=r['reference_test_risk'],candidate_risk=r['candidate_test_risk'],ratios=r['ratios_reference_over_candidate'])
            rows.append(row); (root/'suite_summary.json').write_text(json.dumps(rows,indent=2)); print(row,flush=True)
    with zipfile.ZipFile(root/'RETURN_RESULTS.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in root.rglob('*'):
            if f.is_file() and (f.suffix in ('.json','.csv','.log') or f.name=='paired_predictions.csv.gz'): z.write(f,f.relative_to(root))
    return 0 if all(r['returncode']==0 for r in rows) else 1

if __name__=='__main__': sys.exit(main())
