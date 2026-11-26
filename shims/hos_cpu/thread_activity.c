/*
 * Horizon thread activity and register inspection. Guest code runs on its own
 * stack with HOS TLS; host-side SVC handlers run on the signal stack with
 * Linux TLS. Only guest execution is stopped. An in-flight SVC may finish its
 * kernel-like work, but cannot return to the guest until resumed.
 */
#include <asm/sigcontext.h>
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <string.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#include "cpu_internal.h"

_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "signal handler requires lock-free atomics");
_Static_assert(sizeof(atomic_int) == sizeof(int), "Linux futex word");

/* Use the kernel ABI definitions rather than duplicating the signal record. */
_Static_assert(sizeof(struct fpsimd_context) == 0x210, "Linux FPSIMD signal record");

/* These helpers also run in the signal handler. No pthread locks, allocation,
 * logging or guest TLS accesses are permitted there. */
static void futex_failure(void) {
    static const char msg[] = "switch2pc: thread activity futex failed\n";
    /* Best-effort diagnostic: this fatal path must exit even if stderr fails. */
    ssize_t written = write(STDERR_FILENO, msg, sizeof(msg) - 1);
    (void)written;
    _exit(1);
}

static void wake_phase(hos_thread *t) {
    if (syscall(SYS_futex, &t->phase, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0) < 0) {
        futex_failure();
    }
}

static void wait_phase(hos_thread *t, int phase) {
    if (syscall(SYS_futex, &t->phase, FUTEX_WAIT_PRIVATE, phase, NULL, NULL, 0) < 0 &&
        errno != EAGAIN && errno != EINTR) {
        futex_failure();
    }
}

static int change_phase(hos_thread *t, int from, int to) {
    if (!atomic_compare_exchange_strong(&t->phase, &from, to)) {
        return 0;
    }
    /* Normal guest/SVC transitions have no waiters. Avoid a futex syscall
     * on every supervisor call. */
    if (from == HOS_THREAD_PAUSE_REQUESTED || from == HOS_THREAD_PAUSED_GUEST ||
        from == HOS_THREAD_PAUSED_SVC || to == HOS_THREAD_PAUSED_SVC ||
        to == HOS_THREAD_DEAD) {
        wake_phase(t);
    }
    return 1;
}

static void capture_context(hos_thread *t, const ucontext_t *uc, int in_svc) {
    hos_thread_context *out = &t->context;
    memset(out, 0, sizeof(*out));
    t->context_valid = 0;
    memcpy(out->gpr, uc->uc_mcontext.regs, sizeof(out->gpr));
    out->fp = uc->uc_mcontext.regs[29];
    out->lr = uc->uc_mcontext.regs[30];
    out->sp = uc->uc_mcontext.sp;
    out->pc = uc->uc_mcontext.pc;
    /* EL0-visible AArch64 PSTATE bits, as used by the Horizon context ABI. */
    out->psr = (uint32_t)uc->uc_mcontext.pstate & 0xFF0FFE20u;
    out->tpidr = t->tls;
    if (in_svc) {
        /* Horizon does not expose caller-saved x0..x18 during an SVC. */
        memset(out->gpr, 0, 19 * sizeof(out->gpr[0]));
        out->pc += 4;
    }
    const unsigned char *records = uc->uc_mcontext.__reserved;
    size_t remaining = sizeof(uc->uc_mcontext.__reserved);
    while (remaining >= sizeof(struct _aarch64_ctx)) {
        struct _aarch64_ctx head;
        memcpy(&head, records, sizeof(head));
        if (head.magic == 0 || head.size < sizeof(head) || head.size > remaining ||
            head.size % 16 != 0) {
            break;
        }
        if (head.magic == FPSIMD_MAGIC && head.size == sizeof(struct fpsimd_context)) {
            struct fpsimd_context fp;
            memcpy(&fp, records, sizeof(fp));
            memcpy(out->vectors, fp.vregs, sizeof(out->vectors));
            out->fpsr = fp.fpsr;
            out->fpcr = fp.fpcr;
            t->context_valid = 1;
            return;
        }
        records += head.size;
        remaining -= head.size;
    }
    /* A missing FP record is not a valid all-register snapshot. */
}

void hos_thread_enter_guest(hos_thread *t) {
    if (!change_phase(t, HOS_THREAD_STARTING, HOS_THREAD_GUEST)) {
        futex_failure();
    }
    wake_phase(t);
}

/* Called with the pause signal masked by the synchronous trap handler. */
void hos_thread_enter_svc(hos_thread *t, void *uc) {
    capture_context(t, uc, 1);
    if (!change_phase(t, HOS_THREAD_GUEST, HOS_THREAD_SVC)) {
        if (!change_phase(t, HOS_THREAD_PAUSE_REQUESTED, HOS_THREAD_PAUSED_SVC)) {
            futex_failure(); /* impossible: only this thread enters a trap */
        }
    }
}

void hos_thread_leave_svc(hos_thread *t) {
    for (;;) {
        if (change_phase(t, HOS_THREAD_SVC, HOS_THREAD_GUEST)) {
            return;
        }
        wait_phase(t, HOS_THREAD_PAUSED_SVC);
    }
}

void hos_thread_mark_dead(hos_thread *t) {
    for (;;) {
        int phase = atomic_load(&t->phase);
        if (phase == HOS_THREAD_PAUSED_SVC) {
            wait_phase(t, phase);
        } else if (change_phase(t, phase, HOS_THREAD_DEAD)) {
            return;
        }
    }
}

void hos_thread_pause_signal(void *ucv, int in_game) {
    int saved_errno = errno;
    hos_thread *t = hos_current_thread;
    if (t && atomic_load(&t->phase) == HOS_THREAD_PAUSE_REQUESTED) {
        ucontext_t *uc = ucv;
        /* STARTING is published as GUEST only from the entry trap; all host
         * trap handlers mask this signal. Never snapshot a host frame. */
        if (!in_game) {
            futex_failure();
        }
        capture_context(t, uc, 0);
        if (change_phase(t, HOS_THREAD_PAUSE_REQUESTED, HOS_THREAD_PAUSED_GUEST)) {
            while (atomic_load(&t->phase) == HOS_THREAD_PAUSED_GUEST) {
                wait_phase(t, HOS_THREAD_PAUSED_GUEST);
            }
        }
    }
    errno = saved_errno;
}

static hos_result pause_thread(hos_thread *t) {
    for (;;) {
        int phase = atomic_load(&t->phase);
        switch (phase) {
        case HOS_THREAD_STARTING:
        case HOS_THREAD_PAUSE_REQUESTED:
            wait_phase(t, phase);
            break;
        case HOS_THREAD_GUEST:
            if (change_phase(t, phase, HOS_THREAD_PAUSE_REQUESTED)) {
                /* Linux TID rather than pthread_kill: a detached pthread_t can
                 * cease to be valid when its thread exits. */
                if (syscall(SYS_tgkill, getpid(), t->tid, HOS_PAUSE_SIGNAL) != 0) {
                    if (change_phase(t, HOS_THREAD_PAUSE_REQUESTED, HOS_THREAD_GUEST)) {
                        return HOS_KERNEL_INVALID_STATE;
                    }
                    /* The target entered an SVC or exited concurrently. */
                }
            }
            break;
        case HOS_THREAD_SVC:
            if (change_phase(t, phase, HOS_THREAD_PAUSED_SVC)) {
                return HOS_RESULT_SUCCESS;
            }
            break;
        case HOS_THREAD_PAUSED_GUEST:
        case HOS_THREAD_PAUSED_SVC:
            return HOS_RESULT_SUCCESS;
        default:
            return HOS_KERNEL_INVALID_STATE;
        }
    }
}

/* activity_lock excludes concurrent pause/resume/context operations. */
static hos_result set_activity(hos_thread *t, uint32_t activity) {
    int phase = atomic_load(&t->phase);
    if (activity == 1) {
        if (phase == HOS_THREAD_PAUSED_GUEST || phase == HOS_THREAD_PAUSED_SVC) {
            return HOS_KERNEL_INVALID_STATE;
        }
        return pause_thread(t);
    }
    if (change_phase(t, HOS_THREAD_PAUSED_GUEST, HOS_THREAD_GUEST) ||
        change_phase(t, HOS_THREAD_PAUSED_SVC, HOS_THREAD_SVC)) {
        return HOS_RESULT_SUCCESS;
    }
    return HOS_KERNEL_INVALID_STATE;
}

void svc_set_thread_activity(hos_svc_regs *r) {
    uint32_t activity = (uint32_t)r->x[1];
    if (activity > 1) {
        r->x[0] = HOS_KERNEL_INVALID_ENUM_VALUE;
        return;
    }
    hos_thread *t = hos_thread_acquire((uint32_t)r->x[0]);
    if (!t) {
        r->x[0] = HOS_KERNEL_INVALID_HANDLE;
        return;
    }
    if (t == hos_current_thread) {
        r->x[0] = HOS_KERNEL_BUSY;
    } else {
        pthread_mutex_lock(&t->activity_lock);
        r->x[0] = set_activity(t, activity);
        pthread_mutex_unlock(&t->activity_lock);
    }
    hos_thread_release(t);
}

/* Check the complete output range, not just its first byte. The shim memory
 * map is the existing authority for guest mappings and permissions. */
static int writable_context(uint64_t address) {
    if (!address || address > UINT64_MAX - sizeof(hos_thread_context)) {
        return 0;
    }
    uint64_t end = address + sizeof(hos_thread_context);
    while (address < end) {
        hos_memory_info info;
        hos_mem_query(address, &info);
        if (!(info.perm & HOS_PERM_WRITE) || info.addr > address ||
            info.size <= address - info.addr || info.size > UINT64_MAX - info.addr) {
            return 0;
        }
        address = info.addr + info.size;
    }
    return 1;
}

void svc_get_thread_context3(hos_svc_regs *r) {
    uint64_t address = r->x[0];
    hos_thread *t = hos_thread_acquire((uint32_t)r->x[1]);
    if (!t) {
        r->x[0] = HOS_KERNEL_INVALID_HANDLE;
        return;
    }
    if (t == hos_current_thread) {
        r->x[0] = HOS_KERNEL_BUSY;
    } else if (!writable_context(address)) {
        r->x[0] = HOS_KERNEL_INVALID_POINTER;
    } else {
        pthread_mutex_lock(&t->activity_lock);
        int phase = atomic_load(&t->phase);
        if (phase != HOS_THREAD_PAUSED_GUEST && phase != HOS_THREAD_PAUSED_SVC) {
            r->x[0] = HOS_KERNEL_INVALID_STATE;
        } else if (!t->context_valid) {
            r->x[0] = HOS_KERNEL_NOT_SUPPORTED;
        } else {
            memcpy((void *)(uintptr_t)address, &t->context, sizeof(t->context));
            r->x[0] = HOS_RESULT_SUCCESS;
        }
        pthread_mutex_unlock(&t->activity_lock);
    }
    hos_thread_release(t);
}
