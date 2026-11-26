/* Exercise real guest instructions and the BRK trap path, not a mocked context. */
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

#include "hos_cpu.h"
#include "test.h"

#define STACK_SIZE 0x10000u
#define WAIT_NS 5000000000ull
#define ROOT_SENTINEL 0x1234u
#define VECTOR_BYTE 0x5au

/* The assembly accesses these fields directly, without host libc/TLS. */
typedef struct guest_state {
    atomic_uint ready, gate, count;
    uint64_t tls;
} guest_state;

_Static_assert(offsetof(guest_state, gate) == 4, "guest gate offset");
_Static_assert(offsetof(guest_state, count) == 8, "guest count offset");
_Static_assert(offsetof(guest_state, tls) == 16, "guest TLS offset");

__asm__(".text\n"
        ".p2align 2\n"
        ".globl activity_spin\n"
        "activity_spin:\n"
        "    mov x20, x0\n"
        "    mov x19, #0x1234\n"
        "    mov x29, #0x2345\n"
        "    mov x30, #0x3456\n"
        "    mov x2, #0x400000\n"
        "    msr fpcr, x2\n"
        "    mov x2, #1\n"
        "    msr fpsr, x2\n"
        "    mov x2, #0x40000000\n"
        "    msr nzcv, x2\n"
        "    movi v8.16b, #0x5a\n"
        "    mrs x2, tpidr_el0\n"
        "    str x2, [x20, #16]\n"
        "    mov w1, #1\n"
        "    stlr w1, [x20]\n"
        ".globl activity_spin_loop\n"
        "activity_spin_loop:\n"
        "    add x3, x20, #8\n"
        "    ldr w2, [x3]\n"
        "    add w2, w2, #1\n"
        "    stlr w2, [x3]\n"
        "    add x3, x20, #4\n"
        "    ldar w2, [x3]\n"
        "    cbz w2, activity_spin_loop\n"
        ".globl activity_spin_end\n"
        "activity_spin_end:\n"
        "    brk #0x0a\n"
        "    b .\n"
        ".globl activity_wait\n"
        "activity_wait:\n"
        "    mov x20, x0\n"
        "    mov x19, #0x1234\n"
        "    mov x29, #0x2345\n"
        "    mov x30, #0x3456\n"
        "    mov x2, #0x400000\n"
        "    msr fpcr, x2\n"
        "    mov x2, #1\n"
        "    msr fpsr, x2\n"
        "    mov x2, #0x40000000\n"
        "    msr nzcv, x2\n"
        "    movi v8.16b, #0x5a\n"
        "    mrs x2, tpidr_el0\n"
        "    str x2, [x20, #16]\n"
        "    mov w1, #1\n"
        "    stlr w1, [x20]\n"
        "    add x0, x20, #4\n"
        "    mov w1, #2\n"
        "    mov w2, #0\n"
        "    mov x3, #-1\n"
        "    brk #0x34\n"
        ".globl activity_wait_return\n"
        "activity_wait_return:\n"
        "    add x3, x20, #8\n"
        "    mov w1, #1\n"
        "    stlr w1, [x3]\n"
        "    brk #0x0a\n"
        "    b .\n"
        ".globl activity_text_end\n"
        "activity_text_end:\n");
extern void activity_spin(void), activity_wait(void);
extern const char activity_spin_loop[], activity_spin_end[], activity_wait_return[], activity_text_end[];

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static hos_svc_regs call(uint32_t id, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
    hos_svc_regs r = {{x0, x1, x2, x3, 0, 0, 0, 0}};
    hos_svc_dispatch(id, &r);
    return r;
}

static void init_once(void) {
    static int initialized;
    if (initialized) {
        return;
    }
    uint64_t text = (uintptr_t)activity_spin & ~0xfffull;
    uint64_t end = ((uintptr_t)activity_text_end + 0xfff) & ~0xfffull;
    hos_cpu_params p = {.num_modules = 1,
                        .modules = {{.image_base = text, .image_size = end - text,
                                     .text_size = end - text, .name = "thread_activity"}}};
    if (HOS_FAILED(hos_cpu_init(&p)) || !hos_cpu_adopt_current_thread()) {
        fprintf(stderr, "cannot initialize CPU shim\n");
        exit(1);
    }
    initialized = 1;
}

typedef struct fixture {
    uint32_t handle;
    void *stack;
    hos_thread_context *context;
    guest_state state;
} fixture;

static void setup(fixture *f, void (*entry)(void)) {
    init_once();
    atomic_init(&f->state.ready, 0);
    atomic_init(&f->state.gate, 0);
    atomic_init(&f->state.count, 0);
    f->stack = mmap(NULL, STACK_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    f->context = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (f->stack == MAP_FAILED || (void *)f->context == MAP_FAILED ||
        HOS_FAILED(hos_mem_set((uintptr_t)f->context, 0x1000, HOS_MEM_NORMAL, HOS_PERM_RW, 0))) {
        fprintf(stderr, "cannot allocate fixture\n");
        exit(1);
    }
    hos_svc_regs r = {{0, (uintptr_t)entry, (uintptr_t)&f->state,
                       (uintptr_t)f->stack + STACK_SIZE, 44, 0, 0, 0}};
    hos_svc_dispatch(0x08, &r);
    if (HOS_FAILED(r.x[0])) {
        fprintf(stderr, "cannot create guest thread\n");
        exit(1);
    }
    f->handle = (uint32_t)r.x[1];
}

static uint32_t activity(fixture *f, uint32_t value) {
    return (uint32_t)call(0x32, f->handle, value, 0, 0).x[0];
}

static uint32_t context(fixture *f) {
    return (uint32_t)call(0x33, (uintptr_t)f->context, f->handle, 0, 0).x[0];
}

static uint32_t wait_exit(fixture *f, uint64_t timeout) {
    return (uint32_t)call(0x18, 0, (uintptr_t)&f->handle, 1, timeout).x[0];
}

static void start(fixture *f) {
    uint64_t deadline = now_ns() + WAIT_NS;
    if (HOS_FAILED(call(0x09, f->handle, 0, 0, 0).x[0])) {
        fprintf(stderr, "cannot start guest thread\n");
        exit(1);
    }
    while (!atomic_load(&f->state.ready)) {
        if (now_ns() >= deadline) {
            fprintf(stderr, "guest thread did not reach ready barrier\n");
            exit(1);
        }
        sched_yield();
    }
}

static void teardown(fixture *f) {
    /* Also usable after a failed assertion: unblock the waiter or spin loop,
     * resume if paused, then join before releasing its guest stack. */
    atomic_store(&f->state.gate, 1);
    (void)call(0x35, (uintptr_t)&f->state.gate, 0, 0, UINT32_MAX);
    uint32_t resumed = activity(f, 0);
    if ((resumed != HOS_RESULT_SUCCESS && resumed != HOS_KERNEL_INVALID_STATE) ||
        HOS_FAILED(wait_exit(f, WAIT_NS)) || HOS_FAILED(call(0x16, f->handle, 0, 0, 0).x[0])) {
        fprintf(stderr, "cannot reclaim guest thread after test\n");
        exit(1);
    }
    hos_mem_set((uintptr_t)f->context, 0x1000, HOS_MEM_FREE, 0, 0);
    munmap(f->context, 0x1000);
    munmap(f->stack, STACK_SIZE);
}

static int registers_match(const fixture *f) {
    const hos_thread_context *c = f->context;
    unsigned char expected[16];
    memset(expected, VECTOR_BYTE, sizeof(expected));
    return c->gpr[19] == ROOT_SENTINEL && c->gpr[20] == (uintptr_t)&f->state &&
           c->sp == (uintptr_t)f->stack + STACK_SIZE && c->tpidr == f->state.tls && c->tpidr != 0 &&
           c->fp == 0x2345 && c->lr == 0x3456 && (c->psr & 0xf0000000u) == 0x40000000u &&
           c->fpcr == 0x400000u && c->fpsr == 1 &&
           memcmp(c->vectors[8], expected, sizeof(expected)) == 0;
}

TEST(thread_activity_running_registers_and_repeated_resume) {
    fixture f = {0};
    setup(&f, activity_spin);
    uint32_t before_start = activity(&f, 1);
    start(&f);
    uint32_t before_pause = context(&f);
    uint32_t invalid_activity = activity(&f, 2);
    int correct = 1;
    for (unsigned i = 0; i < 16; i++) {
        if (HOS_FAILED(activity(&f, 1)) || HOS_FAILED(context(&f))) {
            correct = 0;
            break;
        }
        unsigned count = atomic_load(&f.state.count);
        /* Give the scheduler an opportunity to run an incorrectly resumed thread. */
        for (unsigned yield = 0; yield < 32; yield++) {
            sched_yield();
        }
        correct = registers_match(&f) && f.context->pc >= (uintptr_t)activity_spin_loop &&
                  f.context->pc < (uintptr_t)activity_spin_end && atomic_load(&f.state.count) == count &&
                  activity(&f, 1) == HOS_KERNEL_INVALID_STATE &&
                  call(0x33, 0, f.handle, 0, 0).x[0] == HOS_KERNEL_INVALID_POINTER &&
                  call(0x33, (uintptr_t)f.context + 0xff0, f.handle, 0, 0).x[0] == HOS_KERNEL_INVALID_POINTER;
        if (HOS_FAILED(activity(&f, 0)) || !correct || context(&f) != HOS_KERNEL_INVALID_STATE) {
            correct = 0;
            break;
        }
        uint64_t deadline = now_ns() + WAIT_NS;
        while (atomic_load(&f.state.count) == count && now_ns() < deadline) {
            sched_yield();
        }
        if (atomic_load(&f.state.count) == count) {
            correct = 0;
            break;
        }
    }
    teardown(&f);
    ASSERT_EQ(before_start, HOS_KERNEL_INVALID_STATE);
    ASSERT_EQ(before_pause, HOS_KERNEL_INVALID_STATE);
    ASSERT_EQ(invalid_activity, HOS_KERNEL_INVALID_ENUM_VALUE);
    ASSERT_TRUE(correct);
    ASSERT_EQ(activity(&f, 1), HOS_KERNEL_INVALID_HANDLE);
    ASSERT_EQ(call(0x32, 0xFFFF8000u, 1, 0, 0).x[0], HOS_KERNEL_BUSY);
}

TEST(thread_activity_blocked_svc_cannot_return_until_resumed) {
    fixture f = {0};
    setup(&f, activity_wait);
    start(&f);
    uint64_t deadline = now_ns() + WAIT_NS;
    int blocked = 0;
    while (now_ns() < deadline) {
        if (HOS_FAILED(activity(&f, 1)) || HOS_FAILED(context(&f))) {
            break;
        }
        if (f.context->pc == (uintptr_t)activity_wait_return) {
            blocked = 1;
            break;
        }
        if (HOS_FAILED(activity(&f, 0))) {
            break;
        }
        sched_yield();
    }
    int correct = blocked && registers_match(&f);
    if (correct) {
        for (unsigned i = 0; i < 19; i++) {
            correct &= f.context->gpr[i] == 0;
        }
        /* Signal and change the gate even if the SVC has not yet installed its
         * wait node. The condition cannot be lost in either interleaving. */
        correct &= call(0x35, (uintptr_t)&f.state.gate, 1, 0, 1).x[0] == HOS_RESULT_SUCCESS;
        correct &= wait_exit(&f, 0) == HOS_KERNEL_TIMED_OUT && atomic_load(&f.state.count) == 0;
        correct &= activity(&f, 0) == HOS_RESULT_SUCCESS;
        correct &= wait_exit(&f, WAIT_NS) == HOS_RESULT_SUCCESS && atomic_load(&f.state.count) == 1;
    }
    teardown(&f);
    ASSERT_TRUE(correct);
}
