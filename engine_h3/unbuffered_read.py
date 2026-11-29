"""Read the text encoder's tensors past the OS file cache, through one reused staging buffer (台帳 1-303, 方向 A).

The text encoder reads about 24 GiB from its file once per encode stage (the
direct read of ``engine_h3.text_encoder``). Read through the OS cache, a machine
whose main memory cannot keep the file re-reads it from the disk every clip and
pays the cache's copy on top; ``FILE_FLAG_NO_BUFFERING`` reads go from the disk
straight into this module's staging buffer. The buffer is allocated once per
stage (``2**29`` bytes, or ``2**27`` when that cannot be had; pinned when the
device is CUDA: a power of two, so the pinned allocation is not rounded up) and
reused for every tensor; the stage's owner (``H3TextEncoder``) releases it. The
caching host allocator keeps a pinned block once it was taken, so the buffer
stays with the process and the next stage reuses it.

The prefetch (台帳 1-303): while the compute thread runs decoder layer N, one
background thread reads layer N+1's tensors from the disk into the staging
buffer (:meth:`UnbufferedReader.prefetch`); the next
:meth:`UnbufferedReader.read_tensors` for those tensors waits for it and copies
them to the device from the buffer. One rule decides it: a layer is
prefetched only when all of its tensors fit in the buffer at once (one layer
is about 465 MiB: the ``2**29`` buffer holds it, the ``2**27`` one does not, so
a reader on the smaller buffer reads as before). The background thread only
reads the disk into the buffer: it gets the buffer's address as an integer,
opens and closes the file itself, and touches neither torch nor CUDA. The
copies to the device stay on the compute thread, in the same steps, order and
sizes as without the prefetch. Every entry that uses the buffer
(``read_tensors``, ``prefetch``, ``discard_prefetch``, ``close``) first waits
for the background read in flight and takes it off, so the buffer is never
written by the background thread while anything else uses it.

One path to the device for every tensor: an empty uint8 tensor on the device,
the wanted bytes copied into it from the staging buffer one window at a time
(``copy_`` without ``non_blocking``: the copy is done before it returns, so the
buffer can be refilled), then ``.view(dtype).view(shape)``. A tensor larger than
the buffer is read in several windows; the bytes it ends up with are the same.
A prefetched tensor is copied from its own place in the buffer (each tensor of
the layer has one, at a 4,096-byte boundary) in one ``copy_``, as a tensor that
fits in the buffer is without the prefetch. Nothing that points into the
staging buffer is handed out.

``FILE_FLAG_NO_BUFFERING`` needs file offsets, lengths and the buffer address
to be multiples of the volume's sector size; 4,096 is a multiple of every
sector size in use, so each window is widened to 4,096-byte boundaries and the
buffer is used from its first 4,096-aligned address.

Whether the read works here is decided once, when the reader is made: the
staging buffer is allocated (``2**29`` bytes; when that fails, ``2**27``, and
the reader keeps why the first failed in ``prefetch_off_reason``), the file is
opened with ``FILE_FLAG_NO_BUFFERING`` and its first 4,096 bytes are read (on
the compute thread). Any failure there raises
:class:`UnbufferedReadUnavailable` with what failed (the operation and the
Windows error number and text) and the caller reads the buffered way instead. A
read that fails later, in the middle of a stage, is an ordinary ``OSError``:
the buffered read would fail on it too.

The file is opened and closed once per :meth:`UnbufferedReader.read_tensors`
call that reads (one decoder layer, the embedding table, or the vision tower),
as the buffered read does, and once per background read. Messages name the
file by its name only, never its folder.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple

import torch

from engine.sft_quant.sft_reader import TORCH_DTYPES

logger = logging.getLogger(__name__)

#: File offsets, lengths and the buffer address are multiples of this (any sector size divides it).
ALIGN = 4096
#: The staging buffer tried first: 512 MiB. One decoder layer (18 tensors, 487,968,768
#: bytes in 4,096-byte windows) fits in it, so the next layer can be prefetched.
PREFETCH_STAGING_BYTES = 2**29
#: The staging buffer when the first cannot be had: 128 MiB. The largest tensor of a
#: decoder layer is 125 MiB; a whole layer does not fit, so nothing is prefetched.
STAGING_BYTES = 2**27
#: One ReadFile reads at most this much.
MAX_READ = 64 * 2**20

_IS_WINDOWS = sys.platform == "win32"

_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_FLAG_NO_BUFFERING = 0x20000000
_FILE_BEGIN = 0
_FORMAT_MESSAGE_FROM_SYSTEM = 0x00001000
_FORMAT_MESSAGE_IGNORE_INSERTS = 0x00000200
_LANG_EN_US = 0x0409
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class UnbufferedReadUnavailable(RuntimeError):
    """The unbuffered read cannot be used here; ``str()`` says what failed (ASCII, no folder names)."""


def aligned_window(offset: int, nbytes: int, align: int = ALIGN) -> tuple[int, int, int]:
    """``[offset, offset + nbytes)`` -> ``(start, end, shift)``: ``start`` rounded down and
    ``end`` rounded up to multiples of ``align``, ``shift = offset - start`` (where the
    wanted bytes begin in the window)."""
    if offset < 0 or nbytes < 0:
        raise ValueError(f"aligned_window: offset {offset} / nbytes {nbytes} must not be negative")
    start = offset // align * align
    end = -(-(offset + nbytes) // align) * align
    return start, end, offset - start


def _ascii(text: str) -> str:
    """Keep a message ASCII on one line (non-ASCII characters escaped)."""
    return " ".join(str(text).split()).encode("ascii", "backslashreplace").decode("ascii")


_K32 = None


def _kernel32():
    """A private ``kernel32`` with every signature this module calls declared (the
    process-wide ``ctypes.windll.kernel32`` is left as it is)."""
    global _K32
    if _K32 is None:
        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k.CreateFileW.restype = wintypes.HANDLE
        k.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
        k.ReadFile.restype = wintypes.BOOL
        k.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong),
                                       wintypes.DWORD]
        k.SetFilePointerEx.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CloseHandle.restype = wintypes.BOOL
        k.FormatMessageW.argtypes = [wintypes.DWORD, wintypes.LPCVOID, wintypes.DWORD, wintypes.DWORD,
                                     wintypes.LPWSTR, wintypes.DWORD, wintypes.LPVOID]
        k.FormatMessageW.restype = wintypes.DWORD
        _K32 = k
    return _K32


def _win_error_text(code: int) -> str:
    """``error N (text)``; the text is the system's US English one, left out when the
    system has none in English (a localized text would not be ASCII)."""
    try:
        buf = ctypes.create_unicode_buffer(512)
        n = _kernel32().FormatMessageW(
            _FORMAT_MESSAGE_FROM_SYSTEM | _FORMAT_MESSAGE_IGNORE_INSERTS, None, code, _LANG_EN_US, buf, len(buf), None,
        )
        text = " ".join(buf.value[:n].split()) if n else ""
    except Exception:  # noqa: BLE001 -- the number alone is still the fact
        text = ""
    if text and text.isascii():
        return f"error {code} ({text})"
    return f"error {code}"


def _allocate_staging(nbytes: int, pinned: bool) -> torch.Tensor:
    """The staging buffer, exactly ``nbytes`` (not padded: a padded 2**29 would be
    rounded up to 2**30 by the pinned allocator); used from its first aligned byte."""
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)


def _allocation_failure(nbytes: int, pinned: bool, exc: BaseException) -> str:
    """What failed when the staging buffer could not be had (ASCII, one line)."""
    first = str(exc).splitlines()[0] if str(exc) else ""
    return _ascii(
        f"unbuffered read: allocating the {int(nbytes)}-byte staging buffer ({'pinned' if pinned else 'not pinned'}) "
        f"failed: {type(exc).__name__}: {first}"
    )


class _Slot(NamedTuple):
    """One tensor of a prefetch: its aligned window in the file and its place in the buffer."""
    key: str
    info: object        # the header's tensor info (dtype, shape, data_offsets)
    start: int          # the window's first file byte (a multiple of ALIGN)
    length: int         # the window's length (a multiple of ALIGN; 0 for a tensor of 0 bytes)
    shift: int          # where the tensor's bytes begin in the window
    offset: int         # where the window begins in the buffer (a multiple of ALIGN)


class _Pending(NamedTuple):
    """The background read handed to the thread: what it reads, and its future (its seconds)."""
    path: str           # normcase(abspath(path))
    keys: frozenset
    slots: tuple
    future: Future


def _win_failure(operation: str) -> OSError:
    code = ctypes.get_last_error()
    return OSError(f"unbuffered read: {operation} failed: {_win_error_text(code)}")


class UnbufferedReader:
    """``FILE_FLAG_NO_BUFFERING`` reads of one safetensors file through one reused staging buffer.

    Made once per text-encoder stage; :meth:`close` waits for the background
    read, stops the background thread and lets the buffer go (safe to call
    twice, never raises). Construction raises
    :class:`UnbufferedReadUnavailable` when the read cannot be used here.

    ``staging_bytes`` None (the product): :data:`PREFETCH_STAGING_BYTES`, or
    :data:`STAGING_BYTES` when that cannot be allocated (``prefetch_off_reason``
    then says what failed, and the reader has no background thread). An int:
    that size only, with the background thread (the tests).
    """

    def __init__(self, path: str, device, *, staging_bytes: int | None = None) -> None:
        sizes = (PREFETCH_STAGING_BYTES, STAGING_BYTES) if staging_bytes is None else (int(staging_bytes),)
        if sizes[-1] < 3 * ALIGN:
            raise ValueError(f"unbuffered read: staging_bytes {staging_bytes} is below {3 * ALIGN}")
        self.path = str(path)
        self.name = os.path.basename(self.path)
        self.device = torch.device(device)
        self._staging: torch.Tensor | None = None
        self._window: torch.Tensor | None = None
        self._usable = 0
        self._address = 0
        self._executor: ThreadPoolExecutor | None = None
        self._pending: _Pending | None = None
        self._prefetch_layers = 0
        self._wait_seconds = 0.0
        self._bg_seconds = 0.0
        #: The size of the staging buffer allocated (0 until it is).
        self.staging_bytes = 0
        #: Why the first size could not be allocated (ASCII, one line, no folder names);
        #: None when it was (or only one size was asked for).
        self.prefetch_off_reason: str | None = None
        if not _IS_WINDOWS:
            raise UnbufferedReadUnavailable(f"unbuffered read needs Windows (sys.platform is {sys.platform!r})")
        pinned = self.device.type == "cuda"
        staging = None
        for n, size in enumerate(sizes):
            try:
                staging = _allocate_staging(size, pinned)
                break
            except Exception as exc:  # noqa: BLE001 -- any failure to get the buffer means the next size / the buffered read
                reason = _allocation_failure(size, pinned, exc)
                if n + 1 == len(sizes):
                    raise UnbufferedReadUnavailable(reason) from None
                self.prefetch_off_reason = reason
        shift = (-int(staging.data_ptr())) % ALIGN
        usable = (size - shift) // ALIGN * ALIGN
        self._staging = staging
        self._window = staging[shift:shift + usable]
        self._usable = usable
        self._address = int(self._window.data_ptr())   # the background thread gets this integer, never the tensor
        self.staging_bytes = size
        step = "getting the size"
        try:
            try:
                self._file_size = os.path.getsize(self.path)
            except OSError as exc:   # str(exc) would carry the full path
                raise OSError(
                    f"unbuffered read: getting the size of {self.name} failed: {type(exc).__name__} "
                    f"errno {exc.errno} winerror {getattr(exc, 'winerror', None)}"
                ) from None
            step = "opening"
            handle = self._open_handle()
            try:
                step = "the trial read of the first 4096 bytes"
                self._fill(handle, 0, ALIGN, self._address)
                step = "closing"   # only after the trial read succeeded
            finally:
                self._close_handle(handle)
        except Exception as exc:  # noqa: BLE001 -- any failure of the trial means the buffered read
            self.close()
            if isinstance(exc, OSError) and str(exc).startswith("unbuffered read: "):
                reason = str(exc)   # this module's own message: operation, error number and text, file name
            else:
                first = str(exc).splitlines()[0] if str(exc) else ""
                reason = (f"unbuffered read: {step} of {self.name} failed: {type(exc).__name__}: "
                          f"{first.replace(self.path, self.name)}")
            raise UnbufferedReadUnavailable(_ascii(reason)) from None
        if self.prefetch_off_reason is None:
            # The background thread of the prefetch; the reader on the smaller buffer has none.
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-te-read")

    # -- Win32 ------------------------------------------------------------------

    def _open_handle(self):
        handle = _kernel32().CreateFileW(
            self.path, _GENERIC_READ, _FILE_SHARE_READ, None, _OPEN_EXISTING, _FILE_FLAG_NO_BUFFERING, None,
        )
        if handle is None or handle == 0 or handle == _INVALID_HANDLE_VALUE:
            raise _win_failure(f"CreateFileW (FILE_FLAG_NO_BUFFERING) of {self.name}")
        return handle

    def _close_handle(self, handle) -> None:
        if not _kernel32().CloseHandle(handle):
            logger.warning("%s", _ascii(str(_win_failure(f"CloseHandle of {self.name}"))))

    def _read_file(self, handle, address: int, nbytes: int) -> int:
        """One ``ReadFile`` of ``nbytes`` into ``address``; returns the bytes read."""
        from ctypes import wintypes

        got = wintypes.DWORD(0)
        if not _kernel32().ReadFile(handle, ctypes.c_void_p(address), nbytes, ctypes.byref(got), None):
            raise _win_failure(f"ReadFile of {nbytes} bytes of {self.name}")
        return int(got.value)

    def _fill(self, handle, start: int, length: int, address: int) -> int:
        """Read the aligned ``[start, start + length)`` of the file to ``address`` (an
        aligned place in the buffer, as an integer: the background thread calls this
        too); returns the bytes read (fewer only where the file ends)."""
        if not _kernel32().SetFilePointerEx(handle, start, None, _FILE_BEGIN):
            raise _win_failure(f"SetFilePointerEx to {start} in {self.name}")
        got = 0
        while got < length:
            want = min(MAX_READ, length - got)
            n = self._read_file(handle, address + got, want)
            if n != want:
                # Short (or not a multiple of 4,096) only where the file ends.
                if start + got + n != self._file_size:
                    raise OSError(
                        f"unbuffered read: ReadFile returned {n} of {want} bytes at offset {start + got} "
                        f"of {self.name}, before the end of the file ({self._file_size} bytes)"
                    )
                got += n
                break
            got += n
        return got

    # -- read -------------------------------------------------------------------

    def read_tensors(self, path: str, keys: Iterable[str], header, device) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield ``(key, tensor on device)`` for each of ``keys``, in file (data_offsets) order.

        The arguments are those of ``engine.sft_quant.sft_reader.read_tensors``
        plus ``device``; ``path`` must be the file this reader was made for.
        Each tensor owns its own device memory and keeps the file's dtype and
        shape. The file is opened once for the call and closed when it ends.

        First the background read in flight (if any) is waited for and taken
        off. When it read exactly these tensors (the same file, the same set
        of keys), they are copied to the device from the buffer and the
        background read's exception, if it failed, is raised here as it was
        raised there. Any other background read is dropped and the tensors are
        read here.
        """
        if self._window is None:
            raise RuntimeError("unbuffered read: the reader was closed")
        pending = self._settle()   # first: from here on nothing else writes the buffer
        wanted = os.path.normcase(os.path.abspath(str(path)))
        if wanted != os.path.normcase(os.path.abspath(self.path)):
            raise ValueError(f"unbuffered read: this reader reads {self.name}, not {os.path.basename(str(path))}")
        device = torch.device(device)
        keys = list(keys)
        if pending is not None:
            if pending.path == wanted and pending.keys == frozenset(keys):
                pending.future.result()   # the background read's own exception, if it failed
                yield from self._hand_over(pending.slots, device)
                self._prefetch_layers += 1
                return
            self._drop(pending)
        infos = [(key, header.tensors[key]) for key in keys]
        infos.sort(key=lambda item: item[1].data_offsets[0])
        window = self._window
        handle = self._open_handle()
        try:
            for key, info in infos:
                dtype = TORCH_DTYPES.get(info.dtype)
                if dtype is None:
                    raise ValueError(
                        f"unbuffered read: '{key}' has dtype {info.dtype}, which this reader "
                        f"does not handle ({', '.join(TORCH_DTYPES)})"
                    )
                begin, end = info.data_offsets
                nbytes = end - begin
                out = torch.empty(nbytes, dtype=torch.uint8, device=device)
                pos = header.data_base + begin
                stop = pos + nbytes
                done = 0
                while pos < stop:
                    take = min(stop - pos, self._usable - pos % ALIGN)
                    start, finish, shift = aligned_window(pos, take)
                    got = self._fill(handle, start, finish - start, self._address)
                    if got < shift + take:
                        raise OSError(
                            f"unbuffered read: short read for '{key}' in {self.name}: "
                            f"{got} of {shift + take} bytes at offset {start}"
                        )
                    out[done:done + take].copy_(window[shift:shift + take])
                    pos += take
                    done += take
                # out is 1-D, so a 0-dim tensor goes 1-D (1 element) -> () here.
                yield key, out.view(dtype).view(tuple(info.shape))
                del out
        finally:
            self._close_handle(handle)

    def _hand_over(self, slots, device) -> Iterator[tuple[str, torch.Tensor]]:
        """The prefetched tensors, from their places in the buffer, each copied to its own
        device memory in one ``copy_`` (the steps of :meth:`read_tensors`)."""
        window = self._window
        for slot in slots:
            info = slot.info
            dtype = TORCH_DTYPES.get(info.dtype)
            if dtype is None:
                raise ValueError(
                    f"unbuffered read: '{slot.key}' has dtype {info.dtype}, which this reader "
                    f"does not handle ({', '.join(TORCH_DTYPES)})"
                )
            begin, end = info.data_offsets
            nbytes = end - begin
            out = torch.empty(nbytes, dtype=torch.uint8, device=device)
            if nbytes:
                at = slot.offset + slot.shift
                out.copy_(window[at:at + nbytes])
            yield slot.key, out.view(dtype).view(tuple(info.shape))
            del out

    # -- prefetch ---------------------------------------------------------------

    def _plan(self, keys, header) -> tuple[_Slot, ...] | None:
        """Each tensor's window (file order) and its place in the buffer, one after the
        other from the buffer's start; None when they do not fit in the buffer at once."""
        infos = [(key, header.tensors[key]) for key in keys]
        infos.sort(key=lambda item: item[1].data_offsets[0])
        slots = []
        offset = 0
        for key, info in infos:
            begin, end = info.data_offsets
            pos = header.data_base + begin
            if end - begin:
                start, finish, shift = aligned_window(pos, end - begin)
            else:
                start, finish, shift = pos, pos, 0   # 0 bytes: nothing to read
            length = finish - start
            if offset + length > self._usable:
                return None
            slots.append(_Slot(key, info, start, length, shift, offset))
            offset += length
        return tuple(slots)

    def _read_ahead(self, jobs) -> float:
        """The background thread's work: each window from the disk to its place in the
        buffer. Integers only (no torch, no CUDA); its own file handle. Returns its seconds."""
        t0 = time.perf_counter()
        handle = self._open_handle()
        try:
            for key, start, length, need, address in jobs:
                got = self._fill(handle, start, length, address)
                if got < need:
                    raise OSError(
                        f"unbuffered read: short read for '{key}' in {self.name}: "
                        f"{got} of {need} bytes at offset {start}"
                    )
        finally:
            self._close_handle(handle)
        return time.perf_counter() - t0

    def _settle(self) -> _Pending | None:
        """Wait for the background read handed to the thread (if any) and take it off;
        returns it (done). Its exception is not raised here."""
        pending = self._pending
        if pending is None:
            return None
        t0 = time.perf_counter()
        error = pending.future.exception()   # waits for the read
        self._wait_seconds += time.perf_counter() - t0
        self._pending = None   # only once it is done
        if error is None:
            self._bg_seconds += pending.future.result()
        return pending

    def _drop(self, pending: _Pending) -> None:
        """A settled background read nobody takes: logged when it had failed."""
        error = pending.future.exception()
        if error is not None:
            logger.warning("H3 TE prefetch: a background read nobody took had failed: %s",
                           _ascii(f"{type(error).__name__}: {error}"))

    def prefetch(self, path: str, keys: Iterable[str], header) -> bool:
        """Start reading ``keys`` of ``path`` into the buffer on the background thread, for
        the next :meth:`read_tensors` of the same keys; True when started.

        The background read in flight (if any) is waited for and dropped first.
        Refused (False, nothing read) when the tensors do not fit in the buffer
        at once, and by a reader without the background thread or closed.
        Not called while a :meth:`read_tensors` iterator is still open
        (``load_mapped_to`` closes it before it returns).
        """
        pending = self._settle()   # first: from here on nothing else writes the buffer
        if pending is not None:
            self._drop(pending)
        if self._window is None or self._executor is None:
            return False
        wanted = os.path.normcase(os.path.abspath(str(path)))
        if wanted != os.path.normcase(os.path.abspath(self.path)):
            raise ValueError(f"unbuffered read: this reader reads {self.name}, not {os.path.basename(str(path))}")
        keys = list(keys)
        slots = self._plan(keys, header)
        if slots is None:
            return False
        jobs = tuple(
            (s.key, s.start, s.length, s.shift + (s.info.data_offsets[1] - s.info.data_offsets[0]),
             self._address + s.offset)
            for s in slots if s.length
        )
        future = self._executor.submit(self._read_ahead, jobs)
        self._pending = _Pending(wanted, frozenset(keys), slots, future)
        return True

    def discard_prefetch(self) -> None:
        """Wait for the background read in flight (if any) and drop it. Never raises (a
        background read that had failed is logged)."""
        try:
            pending = self._settle()
            if pending is not None:
                self._drop(pending)
        except Exception as exc:  # noqa: BLE001 -- the caller is cleaning up; the fact is logged
            logger.warning("H3 TE prefetch: dropping the background read failed: %s",
                           _ascii(f"{type(exc).__name__}: {exc}"))

    def take_prefetch_counts(self) -> dict:
        """Since the last call: ``prefetch_layers`` (reads handed over from a prefetch),
        ``prefetch_wait_seconds`` (the waits for the background read) and
        ``prefetch_bg_read_seconds`` (the background reads' own seconds); then zero again."""
        counts = {
            "prefetch_layers": self._prefetch_layers,
            "prefetch_wait_seconds": self._wait_seconds,
            "prefetch_bg_read_seconds": self._bg_seconds,
        }
        self._prefetch_layers = 0
        self._wait_seconds = 0.0
        self._bg_seconds = 0.0
        return counts

    # -- close ------------------------------------------------------------------

    def close(self) -> None:
        """Wait for the background read in flight, stop the background thread and let the
        staging buffer go (the caching host allocator keeps a pinned block for the next
        reader). Safe to call twice; never raises."""
        self.discard_prefetch()
        executor, self._executor = self._executor, None
        if executor is not None:
            try:
                executor.shutdown(wait=True)
            except Exception as exc:  # noqa: BLE001 -- the buffer is let go all the same
                logger.warning("H3 TE prefetch: stopping the background thread failed: %s",
                               _ascii(f"{type(exc).__name__}: {exc}"))
        self._window = None
        self._staging = None
        self._usable = 0
        self._address = 0

    @property
    def closed(self) -> bool:
        return self._window is None
