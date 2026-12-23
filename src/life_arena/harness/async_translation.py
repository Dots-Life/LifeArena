"""每进程一个翻译事件循环；将 SDK 的同步 CPU 工作移出沙箱调度循环。"""
from __future__ import annotations
import asyncio
import atexit
import os
import threading

class TranslationWorker:
    def __init__(self):
        self.pid=os.getpid()
        self.loop=asyncio.new_event_loop()
        self.ready=threading.Event()
        self.thread=threading.Thread(target=self._run,name='model-translation',daemon=True)
        self.thread.start()
        if not self.ready.wait(5):raise RuntimeError('translation event loop did not start')

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.ready.set()
        try:self.loop.run_forever()
        finally:
            pending=asyncio.all_tasks(self.loop)
            for task in pending:task.cancel()
            if pending:self.loop.run_until_complete(asyncio.gather(*pending,return_exceptions=True))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.run_until_complete(self.loop.shutdown_default_executor())
            self.loop.close()

    async def call(self,factory):
        if os.getpid()!=self.pid or not self.thread.is_alive():
            raise RuntimeError('translation worker is unavailable')
        future=asyncio.run_coroutine_threadsafe(factory(),self.loop)
        try:return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            future.cancel()
            raise

    def close(self):
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(5)

_worker=None
_lock=threading.Lock()

async def translate(factory):
    global _worker
    with _lock:
        if _worker is None or _worker.pid!=os.getpid():
            _worker=TranslationWorker()
            atexit.register(_worker.close)
    return await _worker.call(factory)
