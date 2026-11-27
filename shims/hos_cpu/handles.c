#include <pthread.h>
#include <string.h>

#include "common/hos_log.h"
#include "cpu_internal.h"

#define MOD          "handle"
#define HANDLE_COUNT 4096
#define HANDLE_BASE  0x100u /* keep clear of 0 and small magic values */

typedef struct handle_slot {
    hos_obj_type type;
    void *obj;
} handle_slot;

static handle_slot g_slots[HANDLE_COUNT];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_next;

uint32_t hos_handle_alloc(hos_obj_type type, void *obj) {
    pthread_mutex_lock(&g_lock);
    for (uint32_t n = 0; n < HANDLE_COUNT; n++) {
        uint32_t i = (g_next + n) % HANDLE_COUNT;
        if (g_slots[i].type == HOS_OBJ_NONE) {
            g_slots[i].type = type;
            g_slots[i].obj = obj;
            g_next = i + 1;
            pthread_mutex_unlock(&g_lock);
            return HANDLE_BASE + i;
        }
    }
    pthread_mutex_unlock(&g_lock);
    HOS_LOGE(MOD, "out of handles");
    return 0;
}

void *hos_handle_lookup(uint32_t handle, hos_obj_type *type) {
    *type = HOS_OBJ_NONE;
    if (handle < HANDLE_BASE || handle - HANDLE_BASE >= HANDLE_COUNT) {
        return NULL;
    }
    pthread_mutex_lock(&g_lock);
    handle_slot s = g_slots[handle - HANDLE_BASE];
    pthread_mutex_unlock(&g_lock);
    *type = s.type;
    return s.obj;
}

void *hos_handle_get(uint32_t handle, hos_obj_type type) {
    hos_obj_type t;
    void *obj = hos_handle_lookup(handle, &t);
    return (obj && t == type) ? obj : NULL;
}

/* A close and a control operation must not race with reclamation of the thread. */
hos_thread *hos_thread_acquire(uint32_t handle) {
    if (handle == HOS_HANDLE_CURRENT_THREAD) {
        hos_thread *t = hos_current_thread;
        if (t) {
            hos_thread_retain(t);
        }
        return t;
    }
    if (handle < HANDLE_BASE || handle - HANDLE_BASE >= HANDLE_COUNT) {
        return NULL;
    }
    pthread_mutex_lock(&g_lock);
    handle_slot *s = &g_slots[handle - HANDLE_BASE];
    hos_thread *t = s->type == HOS_OBJ_THREAD ? s->obj : NULL;
    if (t) {
        hos_thread_retain(t);
    }
    pthread_mutex_unlock(&g_lock);
    return t;
}

hos_session *hos_session_acquire(uint32_t handle) {
    if (handle < HANDLE_BASE || handle - HANDLE_BASE >= HANDLE_COUNT) {
        return NULL;
    }
    pthread_mutex_lock(&g_lock);
    handle_slot *slot = &g_slots[handle - HANDLE_BASE];
    hos_session *session = slot->type == HOS_OBJ_SESSION ? slot->obj : NULL;
    if (session) {
        hos_session_retain(session);
    }
    pthread_mutex_unlock(&g_lock);
    return session;
}

hos_result hos_handle_take(uint32_t handle, hos_obj_type *type, void **obj) {
    *type = HOS_OBJ_NONE;
    *obj = NULL;
    if (handle < HANDLE_BASE || handle - HANDLE_BASE >= HANDLE_COUNT) {
        return HOS_KERNEL_INVALID_HANDLE;
    }
    pthread_mutex_lock(&g_lock);
    handle_slot *s = &g_slots[handle - HANDLE_BASE];
    hos_result r = (s->type == HOS_OBJ_NONE) ? HOS_KERNEL_INVALID_HANDLE : HOS_RESULT_SUCCESS;
    *type = s->type;
    *obj = s->obj;
    s->type = HOS_OBJ_NONE;
    s->obj = NULL;
    pthread_mutex_unlock(&g_lock);
    return r;
}

hos_result hos_handle_close(uint32_t handle) {
    hos_obj_type type;
    void *obj;
    return hos_handle_take(handle, &type, &obj);
}

uint32_t hos_ipc_copy_handle(uint32_t handle) {
    if (handle < HANDLE_BASE || handle - HANDLE_BASE >= HANDLE_COUNT) {
        return 0;
    }
    pthread_mutex_lock(&g_lock);
    handle_slot slot = g_slots[handle - HANDLE_BASE];
    switch (slot.type) {
    case HOS_OBJ_READABLE_EVENT:
    case HOS_OBJ_WRITABLE_EVENT:
        __atomic_add_fetch(&((hos_event *)slot.obj)->refs, 1, __ATOMIC_SEQ_CST);
        break;
    case HOS_OBJ_SHARED_MEMORY:
        __atomic_add_fetch(&((hos_shmem *)slot.obj)->refs, 1, __ATOMIC_SEQ_CST);
        break;
    default:
        pthread_mutex_unlock(&g_lock);
        return 0;
    }
    pthread_mutex_unlock(&g_lock);
    uint32_t copy = hos_handle_alloc(slot.type, slot.obj);
    if (!copy) {
        if (slot.type == HOS_OBJ_SHARED_MEMORY) {
            hos_shmem_release(slot.obj);
        } else {
            hos_event_release(slot.obj);
        }
    }
    return copy;
}
