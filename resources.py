"""Per-run telemetry. GPU allocator peaks are exact worker counters; sampled
process-tree RSS/CPU/GPU memory and device utilization are approximations.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json, os, platform, shutil, subprocess, threading, time
import psutil
import pandas as pd
from common import json_write,csv_write

def utc():return datetime.now(timezone.utc).isoformat()
def size_bytes(path):
    p=Path(path)
    if not p.exists():return 0
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
def command(args):
    try:return subprocess.check_output(args,text=True,stderr=subprocess.DEVNULL,timeout=10).strip()
    except (OSError,subprocess.SubprocessError):return ''
def number(v):
    try:return float(v.strip())
    except (ValueError,TypeError):return None

def gpu_snapshot():
    raw=command(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits']);rows=[]
    for line in raw.splitlines():
        a=[s.strip() for s in line.split(',')]
        if len(a)==6:rows.append({'gpu_index':a[0],'uuid':a[1],'name':a[2],'total_mib':number(a[3]),'device_used_mib':number(a[4]),'device_util_pct':number(a[5])})
    apps=command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits']);procs=[]
    for line in apps.splitlines():
        a=[s.strip() for s in line.split(',')]
        if len(a)==3:
            try:procs.append((a[0],int(a[1]),number(a[2])))
            except ValueError:pass
    return rows,procs

class Monitor:
    def __init__(self,report,cache,cfg):
        self.report=Path(report);self.cache=Path(cache);self.cfg=cfg;self.parent=psutil.Process(os.getpid());self.interval=cfg['resource_sample_seconds'];self.stages=[];self.run_start=time.monotonic();self.run_utc=utc()
        g,_=gpu_snapshot();json_write({'platform':platform.platform(),'hostname':platform.node(),'python':platform.python_version(),'cpu_logical':psutil.cpu_count(),'cpu_physical':psutil.cpu_count(logical=False),'host_ram_gib':psutil.virtual_memory().total/2**30,'gpus':g,'disk_total_gib':shutil.disk_usage(self.report).total/2**30,'disk_free_gib':shutil.disk_usage(self.report).free/2**30},self.report/'hardware.json')
    def snapshot(self):
        processes=[self.parent]+self.parent.children(recursive=True);cpu={};rss=0;pids=set()
        for p in processes:
            try:
                c=p.cpu_times();cpu[(p.pid,p.create_time())]=c.user+c.system;rss+=p.memory_info().rss;pids.add(p.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        g,apps=gpu_snapshot();owned={};
        for uuid,pid,mib in apps:
            if pid in pids and mib is not None:owned[uuid]=owned.get(uuid,0.)+mib
        return {'rss_mib':rss/2**20,'cpu':cpu,'host_used_mib':(psutil.virtual_memory().total-psutil.virtual_memory().available)/2**20,'gpu_owned_mib':sum(owned.values()),'gpu':[{**r,'process_tree_used_mib':owned.get(r['uuid'],0.)} for r in g]}
    @contextmanager
    def stage(self,name):
        print(f'\n=== {name} ===',flush=True);start=time.monotonic();start_utc=utc();before=size_bytes(self.cache);run_before=size_bytes(self.report.parent);stop=threading.Event();snapshots=[];errors=[]
        def collect():
            try:snapshots.append((time.monotonic()-start,self.snapshot()))
            except Exception as e:errors.append(str(e))
        collect()
        def loop():
            while not stop.wait(self.interval):collect()
        thread=threading.Thread(target=loop,daemon=True);thread.start();status='success';err=''
        try:yield
        except BaseException as e:status='failed';err=f'{type(e).__name__}: {e}';raise
        finally:
            stop.set();thread.join();collect();duration=time.monotonic()-start;first=snapshots[0][1]['cpu'] if snapshots else {};maxcpu={}
            for _,s in snapshots:
                for key,val in s['cpu'].items():maxcpu[key]=max(maxcpu.get(key,0.),val)
            cpu=sum(max(0.,v-first.get(k,0.)) for k,v in maxcpu.items());gpu_peaks={}
            for _,s in snapshots:
                for g in s['gpu']:
                    k=g['gpu_index'];d=gpu_peaks.setdefault(k,{'process_peak_mib':0.,'device_peak_mib':0.,'device_peak_util_pct':0.});d['process_peak_mib']=max(d['process_peak_mib'],g['process_tree_used_mib']);d['device_peak_mib']=max(d['device_peak_mib'],g['device_used_mib'] or 0.);d['device_peak_util_pct']=max(d['device_peak_util_pct'],g['device_util_pct'] or 0.)
            row={'stage':name,'status':status,'start_utc':start_utc,'wall_seconds':duration,'cpu_seconds_sampled':cpu,'peak_process_tree_rss_mib':max((s['rss_mib'] for _,s in snapshots),default=None),'peak_host_used_mib':max((s['host_used_mib'] for _,s in snapshots),default=None),'peak_owned_gpu_mib_sampled':max((s['gpu_owned_mib'] for _,s in snapshots),default=None),'cache_growth_bytes':size_bytes(self.cache)-before,'run_growth_bytes':size_bytes(self.report.parent)-run_before,'sample_count':len(snapshots),'gpu_peaks_json':json.dumps(gpu_peaks),'error':err,'telemetry_errors':'; '.join(errors)};self.stages.append(row);csv_write(pd.DataFrame(self.stages),self.report/'resource_usage.csv')
            # Keep raw samples for audit and plots, without process IDs or CPU dicts.
            samples=[]
            for t,s in snapshots:
                samples.append({'elapsed_seconds':t,'process_tree_rss_mib':s['rss_mib'],'host_used_mib':s['host_used_mib'],'owned_gpu_mib':s['gpu_owned_mib'],'gpu_json':json.dumps(s['gpu'])})
            csv_write(pd.DataFrame(samples),self.report/f'resource_samples_{name}.csv');print(f'{name}: {duration:.1f} s ({status})',flush=True)
    def finish(self,status,extra=None):
        workers=[]
        for p in sorted(self.report.glob('*_gpu*_stats.json')):
            try:workers.append(json.loads(p.read_text()))
            except Exception:pass
        if workers:csv_write(pd.DataFrame(workers),self.report/'gpu_workers.csv')
        caches=[]
        for p in sorted(self.report.glob('*_cache.json')):
            try:caches.append(json.loads(p.read_text()))
            except Exception:pass
        if caches:csv_write(pd.DataFrame(caches),self.report/'cache_reuse.csv')
        # GPU-hours count elapsed time a GPU was assigned to each completed worker,
        # including loading/IO; not kernel-only time. Failed workers may be absent.
        summary={'status':status,'start_utc':self.run_utc,'end_utc':utc(),'wall_seconds':time.monotonic()-self.run_start,'cpu_seconds_sampled':sum(r['cpu_seconds_sampled'] for r in self.stages),'peak_process_tree_rss_mib':max((r['peak_process_tree_rss_mib'] or 0 for r in self.stages),default=0),'peak_owned_gpu_mib_sampled':max((r['peak_owned_gpu_mib_sampled'] or 0 for r in self.stages),default=0),'max_worker_peak_allocated_mib':max((r['peak_allocated_mib'] for r in workers),default=0),'max_worker_peak_reserved_mib':max((r['peak_reserved_mib'] for r in workers),default=0),'gpu_hours_completed_workers':sum(r['seconds'] for r in workers)/3600,'fresh_model_sample_forwards':sum(r['samples'] for r in workers),'fresh_model_tokens':sum(r['tokens'] for r in workers),'cache_bytes':size_bytes(self.cache),'run_bytes':size_bytes(self.report.parent),'stages':len(self.stages),'note':'RSS sums can double-count shared pages. CPU/GPU process attribution is sampled; very short workers may be missed. GPU-hours are allocated worker time, not measured kernel utilization. Failed worker costs may be incomplete. Cache reuse counts are measured; counterfactual time savings are not estimated.'}
        summary['pca_gpu_stage_hours']=sum(r['wall_seconds'] for r in self.stages if r['stage']=='whole_sequence_pca_logistic')/3600
        summary['gpu_stage_hours_approx']=summary['gpu_hours_completed_workers']+summary['pca_gpu_stage_hours']
        summary['note'] += ' PCA GPU-stage hours include CPU logistic regression and I/O; not GPU kernel utilisation.'
        if extra:summary.update(extra)
        json_write(summary,self.report/'runtime_summary.json')
