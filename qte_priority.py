"""Windows scheduling tweaks so the analysis keeps up while a game loads the CPU and GPU.

Every tweak is best effort: a refusal by Windows leaves the default behaviour.
"""
import ctypes
import sys

HIGH_PRIORITY_CLASS = 0x00000080
THREAD_PRIORITY_HIGHEST = 2
PROCESS_POWER_THROTTLING = 4                     # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
THROTTLE_EXECUTION_SPEED = 0x1                   # "efficiency mode" (EcoQoS: slow cores, low clocks)
THROTTLE_IGNORE_TIMER_RESOLUTION = 0x4           # Windows 11 ignores timeBeginPeriod in background
GPU_PRIORITY_HIGH = 4                            # D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                ("StateMask", ctypes.c_ulong)]


def raise_process_priority():
    """Apply the process-wide tweaks; returns the names of those Windows accepted."""
    if sys.platform != "win32":
        return []
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    process = ctypes.c_void_p(kernel32.GetCurrentProcess())
    applied = []
    try:
        timer = ctypes.windll.winmm.timeBeginPeriod(1) == 0   # 1 ms timer for sleeps / frame cap
        if timer:
            applied.append("timer 1 ms")
    except OSError:
        pass
    if kernel32.SetPriorityClass(process, HIGH_PRIORITY_CLASS):
        applied.append("CPU high")
    # The game is the foreground window: without this, Windows 11 may throttle this process.
    state = _PowerThrottlingState(1, THROTTLE_EXECUTION_SPEED | THROTTLE_IGNORE_TIMER_RESOLUTION, 0)
    try:
        if kernel32.SetProcessInformation(process, PROCESS_POWER_THROTTLING,
                                          ctypes.byref(state), ctypes.sizeof(state)):
            applied.append("no throttling")
    except AttributeError:                           # Windows older than 8
        pass
    # GPU scheduling: the ~1 ms of inference and the capture copy are not queued behind the game.
    try:
        set_gpu_priority = ctypes.windll.gdi32.D3DKMTSetProcessSchedulingPriorityClass
        set_gpu_priority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        set_gpu_priority.restype = ctypes.c_long
        if set_gpu_priority(process, GPU_PRIORITY_HIGH) == 0:
            applied.append("GPU high")
    except (AttributeError, OSError):
        pass
    return applied


def raise_thread_priority():
    """Call from the analysis thread itself."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentThread.restype = ctypes.c_void_p
    return bool(kernel32.SetThreadPriority(ctypes.c_void_p(kernel32.GetCurrentThread()),
                                           THREAD_PRIORITY_HIGHEST))
