"""Asks the kernel to drop its cached copy of the given folders' files (posix_fadvise, no privileges, the files are only opened for reading). The memory of the Jetson is shared by
the CPU and the GPU, and CUDA cannot always reclaim the file cache in time. usage: release_cache.py FOLDER..."""
import os, sys
n = 0
for top in sys.argv[1:]:
    for d, _, fs in os.walk(top):
        for f in fs:
            try: fd = os.open(os.path.join(d, f), os.O_RDONLY)
            except OSError: continue
            try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); n += 1
            except OSError: pass
            finally: os.close(fd)
free = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith(("MemFree", "MemAvailable"))}
print(f"cache of {n} files released; {free}", file=sys.stderr)
