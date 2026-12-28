"""Bound work triggered by widgets. Only the notebook thread may publish UI updates."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, local

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="geoastra")


_state = local()


def checkpoint():
    """Stop issuing more requests after cancellation, between batches of native reads."""
    flag = getattr(_state, "stop", None)
    if flag is not None and flag.is_set():
        raise asyncio.CancelledError


async def background(work, timeout=90):
    stop = Event()

    def execute():
        _state.stop = stop
        try:
            checkpoint()
            return work()
        finally:
            del _state.stop

    future = asyncio.get_running_loop().run_in_executor(_POOL, execute)
    try:
        return await asyncio.wait_for(future, timeout)
    except asyncio.TimeoutError:
        raise ValueError("The request timed out. Try again with a smaller area or shorter date range.") from None
    finally:
        stop.set()


class Job:
    """One replaceable operation per panel. A running native read may finish after cancellation."""

    def __init__(self, update, error):
        self.update, self.error = update, error
        self.task = self.stop = None

    def cancel(self):
        if self.task is not None:
            self.stop.set()
            self.task.cancel()
            self.task = None
            self.update("")

    def start(self, label, work, publish, *, timeout=90, interactive=True):
        """work(notify) runs off-thread. notify(fn, *args) schedules progress on the UI thread."""
        self.cancel()
        try:
            loop = asyncio.get_running_loop() if interactive else None
        except RuntimeError:
            loop = None
        if loop is None:
            return publish(work(lambda fn, *args: fn(*args)))

        stop = self.stop = Event()

        def notify(fn, *args):
            checkpoint()
            if stop.is_set():
                raise asyncio.CancelledError
            loop.call_soon_threadsafe(lambda: not stop.is_set() and fn(*args))

        async def execute():
            try:
                result = await background(lambda: work(notify), timeout)
                if not stop.is_set():
                    self.task = None
                    self.update("")
                    publish(result)
            except Exception as exc:
                if not stop.is_set():
                    self.error(exc)
            finally:
                stop.set()
                if self.task is asyncio.current_task():
                    self.task = None
                    self.update("")

        self.update(label)
        self.task = loop.create_task(execute())
        return self.task
