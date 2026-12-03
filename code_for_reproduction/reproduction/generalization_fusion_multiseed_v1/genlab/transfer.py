"""Copy completed immutable tasks across machines, preserving unique run namespaces."""
from .common import ROOT, read, write, sha, identity, run_path, safe_name
from .jobs import verify_task
from pathlib import Path, PurePosixPath
import io
import json
import shutil
import tarfile
import tempfile
import time
from filelock import FileLock


def export_run(run,output):
    output=Path(output)
    if output.exists():raise ValueError('Output archive already exists; use a new filename.')
    files={'run.json':run/'run.json'};tasks=[]
    for marker in sorted((run/'tasks').glob('*/DONE.json')):
        m=verify_task(marker.parent);tasks.append(m['task']['id'])
        files[marker.relative_to(run).as_posix()]=marker
        for name in m['files']:
            p=marker.parent/name;files[p.relative_to(run).as_posix()]=p
    if not tasks:raise ValueError('No complete tasks to export yet.')
    manifest={'run_id':run.name,'identity':identity(),'tasks':tasks,'created_at':time.time(),
              'files':{name:sha(p) for name,p in files.items()}}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output,'w:gz') as tar:
        for name,p in files.items():tar.add(p,arcname=name,recursive=False)
        data=json.dumps(manifest,indent=2).encode();info=tarfile.TarInfo('TRANSFER.json');info.size=len(data);tar.addfile(info,io.BytesIO(data))
    output.with_name(output.name+'.sha256').write_text(sha(output)+'  '+output.name+'\n',encoding='utf-8')
    print(f'Exported {len(tasks)} complete tasks: {output}')


def import_run(archive):
    with tempfile.TemporaryDirectory(prefix='import_',dir=ROOT/'outputs') as temp:
        temp=Path(temp)
        with tarfile.open(archive,'r:gz') as tar:
            members=tar.getmembers();names=[m.name for m in members]
            if len(names)!=len(set(names)):raise ValueError('Duplicate archive entries')
            for m in members:
                p=PurePosixPath(m.name)
                if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name:
                    raise ValueError('Unsafe archive member')
            manifest=json.load(tar.extractfile('TRANSFER.json'))
            if manifest['identity']!=identity():raise ValueError('Different experiment version')
            if set(names)!=set(manifest['files'])|{'TRANSFER.json'}:raise ValueError('Archive listing mismatch')
            for name,digest in manifest['files'].items():
                if name!='run.json' and not any(name.startswith('tasks/'+safe_name(t)+'/') for t in manifest['tasks']):
                    raise ValueError('Unexpected payload')
                p=temp/name;p.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(name) as source,p.open('wb') as dest:shutil.copyfileobj(source,dest)
                if sha(p)!=digest:raise ValueError('Corrupt archive content')
        dest=run_path(manifest['run_id']);dest.mkdir(parents=True,exist_ok=True)
        with FileLock(str(dest/'scheduler.lock'),timeout=0):
            if (dest/'run.json').exists() and sha(dest/'run.json')!=sha(temp/'run.json'):raise ValueError('Run namespace collision')
            for tid in manifest['tasks']:
                verify_task(temp/'tasks'/tid)
                target=dest/'tasks'/tid
                if target.exists():
                    if not (target/'DONE.json').exists():raise ValueError(f'Incomplete destination conflict: {tid}')
                    verify_task(target)
                    if sha(target/'DONE.json')!=sha(temp/'tasks'/tid/'DONE.json'):raise ValueError(f'Different complete task: {tid}')
            if not (dest/'run.json').exists():shutil.copy2(temp/'run.json',dest/'run.json')
            imported=[]
            for tid in manifest['tasks']:
                target=dest/'tasks'/tid
                if target.exists():continue
                target.parent.mkdir(exist_ok=True);shutil.move(str(temp/'tasks'/tid),str(target));imported.append(tid)
            write(dest/'imports'/f'{time.time_ns()}.json',{'archive_sha256':sha(archive),'tasks_added':imported})
        print(f'Imported {len(imported)} new tasks into {dest}; matching completed tasks skipped.')
