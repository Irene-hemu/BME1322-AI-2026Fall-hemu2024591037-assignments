"""Sample resident memory of a training process and its data workers."""
import argparse
import json
import threading
import time
from pathlib import Path

import psutil


class MemorySampler:
    def __init__(self,pid=None):
        self.process=psutil.Process(pid)
        self.peak_rss=0
        self.samples=0
        self.done=threading.Event()
        self.thread=threading.Thread(target=self._sample,daemon=True)

    def _sample(self):
        while not self.done.is_set():
            try:
                processes=[self.process]+self.process.children(recursive=True)
                resident=0
                for process in processes:
                    try:
                        resident+=process.memory_info().rss
                    except (psutil.NoSuchProcess,psutil.AccessDenied):
                        pass
                self.peak_rss=max(self.peak_rss,resident)
                self.samples+=1
            except psutil.NoSuchProcess:
                break
            self.done.wait(.25)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.done.set()
        self.thread.join()
        return dict(peak_rss_bytes=self.peak_rss,samples=self.samples,
                    sampling_seconds=.25,scope='parent and all data workers; sum of process RSS')


def monitor_existing(pid,root):
    process=psutil.Process(pid)
    records={}
    root=Path(root)
    while process.is_running():
        logs=list(root.rglob('log.csv'))
        if logs:
            active=max(logs,key=lambda p:p.stat().st_mtime)
            if (active.parent/'metrics.json').exists():
                time.sleep(.5)
                continue
            total=0
            for p in [process]+process.children(recursive=True):
                try:
                    total+=p.memory_info().rss
                except (psutil.NoSuchProcess,psutil.AccessDenied):
                    pass
            key=str(active.parent)
            if key not in records:
                previous=active.parent/'memory.json'
                records[key]=(json.loads(previous.read_text()) if previous.exists() else
                              dict(peak_rss_bytes=0,samples=0,sampling_seconds=.5,
                                   scope='parent and data-worker RSS sum; external sampler'))
            record=records[key]
            record['peak_rss_bytes']=max(record['peak_rss_bytes'],total)
            record['samples']+=1
            temporary=active.parent/'memory.tmp'
            temporary.write_text(json.dumps(record,indent=2))
            temporary.replace(active.parent/'memory.json')
        time.sleep(.5)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    monitor_existing(args.pid,args.root)
