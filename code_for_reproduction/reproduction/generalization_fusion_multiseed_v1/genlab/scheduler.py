"""Cross-platform subprocess scheduler using OS-released filelock locks."""
from .common import ROOT, read, write, runtime
import os
import shutil
import signal
import subprocess
import sys
import time
from filelock import FileLock


def schedule(run,tasks,parallel):
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    with FileLock(str(run/'scheduler.lock'),timeout=0):
        write(run/f'host_{time.time_ns()}.json',runtime())
        old_plan=run/'plan.json'
        if old_plan.exists() and read(old_plan)!=tasks:raise ValueError('Existing run has a different task plan; use a new run ID.')
        write(old_plan,tasks)
        from .jobs import verify_task
        done=set()
        for task in tasks:
            directory=run/'tasks'/task['id']
            if (directory/'DONE.json').exists():verify_task(directory);done.add(task['id'])
        active={};failures=[];last_summary=0
        while True:
            for tid,(proc,log,task) in list(active.items()):
                rc=proc.poll()
                if rc is None:continue
                log.close();del active[tid]
                if rc==0 and (run/'tasks'/tid/'DONE.json').exists():
                    verify_task(run/'tasks'/tid);done.add(tid)
                else:failures.append({'task':tid,'exit_code':rc});stopped=True
            if (run/'STOP').exists():stopped=True
            if shutil.disk_usage(run).free<8*1024**3:
                if not any(f.get('reason')=='low_disk' for f in failures):failures.append({'reason':'low_disk'})
                stopped=True
            if not stopped:
                for task in tasks:
                    if len(active)>=parallel:break
                    if task['id'] in done or task['id'] in active or not set(task['depends'])<=done:continue
                    logs=run/'logs';logs.mkdir(exist_ok=True)
                    log=(logs/(task['id']+'.log')).open('a',encoding='utf-8')
                    proc=subprocess.Popen([sys.executable,str(ROOT/'run.py'),'_worker','--run-id',run.name,'--task',task['id']],
                        cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    active[task['id']]=(proc,log,task)
            progress=[]
            for tid,(proc,_,task) in active.items():
                directory=run/'tasks'/tid;info={'task':tid,'pid':proc.pid}
                for filename in ['progress.json','episodes.json','tuning_progress.json']:
                    f=directory/filename
                    if f.exists():
                        data=read(f)
                        info[filename] = ({'episodes_completed':len(data['episodes'])} if filename=='episodes.json' else
                                           {'candidates_completed':len(data['candidates'])} if filename=='tuning_progress.json' else data)
                progress.append(info)
            complete=len(done)==len(tasks)
            write(run/'STATUS.json',{'phase':'complete' if complete else 'draining' if stopped and active else 'stopped' if stopped else 'running',
                'pid':os.getpid(),'updated_at':time.time(),'tasks_completed':len(done),'tasks_total':len(tasks),
                'trainings_completed':sum(t['kind']=='train' and t['id'] in done for t in tasks),
                'trainings_total':sum(t['kind']=='train' for t in tasks),'active':progress,'failures':failures})
            if time.time()-last_summary>300 or complete:
                # Separate global lock also protects reports when two local suites coexist.
                with (run/'summary.log').open('a',encoding='utf-8') as log:
                    rc=subprocess.run([sys.executable,str(ROOT/'run.py'),'summarize'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
                if rc:write(run/'SUMMARY_ERROR.json',{'return_code':rc,'time':time.time(),'log':'summary.log'})
                last_summary=time.time()
            if complete or (stopped and not active):break
            time.sleep(3)


def detach(arguments,run):
    kwargs={'start_new_session':True} if os.name!='nt' else {
        'creationflags':subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP}
    with (run/'supervisor.log').open('a',encoding='utf-8') as log:
        proc=subprocess.Popen([sys.executable,str(ROOT/'run.py'),*arguments],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,**kwargs)
    print(f'Start requested: PID {proc.pid}. Check {run / "STATUS.json"} and supervisor.log',flush=True)
