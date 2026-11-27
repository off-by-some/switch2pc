/*
 * IPC transport through the dispatcher: sm, lm, domains, TIPC. Uses the same
 * header-only client the kernel_test module uses. ARM64 only.
 */

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hos_log.h"
#include "hos_cpu.h"
#include "hos_ipc.h"
#include "ipc_client.h"
#include "test.h"

static int g_inited;

static void init_once(void) {
    if (g_inited) {
        return;
    }
    g_inited = 1;
    hos_log_set_level(HOS_LOG_WARN);
    static uint8_t fake_image[0x2000] __attribute__((aligned(0x1000)));
    hos_cpu_params p = {
        .num_modules = 1,
        .modules = {{.image_base = (uint64_t)fake_image,
                     .image_size = sizeof(fake_image),
                     .text_size = 0x1000,
                     .name = "test_ipc"}},
    };
    if (HOS_FAILED(hos_cpu_init(&p)) || !hos_cpu_adopt_current_thread()) {
        fprintf(stderr, "init failed\n");
        exit(1);
    }
}

static hos_svc_regs call(uint32_t id, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3) {
    hos_svc_regs r = {{x0, x1, x2, x3, 0, 0, 0, 0}};
    hos_svc_dispatch(id, &r);
    return r;
}

static uint32_t connect_sm(void) {
    hos_svc_regs r = call(0x1F, 0, (uint64_t) "sm:", 0, 0);
    return r.x[0] == 0 ? (uint32_t)r.x[1] : 0;
}

static uint32_t ipc_call(uint32_t session, const ipc_request *req, ipc_response *resp) {
    uint32_t *tls = hos_cpu_current_tls();
    ipc_write_request(tls, req);
    hos_svc_regs r = call(0x21, session, 0, 0, 0);
    if (r.x[0] != 0) {
        return (uint32_t)r.x[0];
    }
    if (ipc_parse_response(tls, resp, req->domain, req->type >= 16) != 0) {
        return 0xFFFFFFFFu;
    }
    return resp->result;
}

static uint64_t service_name(const char *s) {
    uint64_t v = 0;
    for (int i = 0; i < 8 && s[i]; i++) {
        v |= (uint64_t)(uint8_t)s[i] << (8 * i);
    }
    return v;
}

TEST(ipc_connect_named_port) {
    init_once();
    uint32_t sm = connect_sm();
    ASSERT_TRUE(sm != 0);
    hos_svc_regs r = call(0x1F, 0, (uint64_t) "nope", 0, 0);
    ASSERT_EQ(r.x[0], HOS_KERNEL_NOT_FOUND);
    r = call(0x16, sm, 0, 0, 0);
    ASSERT_EQ(r.x[0], HOS_RESULT_SUCCESS);
    r = call(0x21, sm, 0, 0, 0);
    ASSERT_EQ(r.x[0], HOS_KERNEL_INVALID_HANDLE);
}

TEST(ipc_sm_get_service_cmif_and_tipc) {
    init_once();
    uint32_t sm = connect_sm();
    ASSERT_TRUE(sm != 0);

    ipc_response resp;
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 0, .send_pid = 1};
    ASSERT_EQ(ipc_call(sm, &req, &resp), 0);

    uint64_t name = service_name("lm");
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 1, .data = &name, .data_size = 8};
    ASSERT_EQ(ipc_call(sm, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    ASSERT_TRUE(resp.move_handles[0] != 0);
    ASSERT_EQ(call(0x16, resp.move_handles[0], 0, 0, 0).x[0], 0);

    name = service_name("absent");
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 1, .data = &name, .data_size = 8};
    ASSERT_EQ(ipc_call(sm, &req, &resp), HOS_RESULT_MAKE(21, 8));

    name = service_name("lm");
    req = (ipc_request){.type = IPC_TYPE_TIPC(1), .data = &name, .data_size = 8};
    ASSERT_EQ(ipc_call(sm, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    ASSERT_EQ(call(0x16, resp.move_handles[0], 0, 0, 0).x[0], 0);

    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

static uint32_t get_service(uint32_t sm, const char *name) {
    ipc_response resp;
    uint64_t n = service_name(name);
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 1, .data = &n, .data_size = 8};
    if (ipc_call(sm, &req, &resp) != 0 || resp.num_move != 1) {
        return 0;
    }
    return resp.move_handles[0];
}

TEST(ipc_cloned_sessions_share_only_existing_domains) {
    init_once();
    uint32_t sm = connect_sm();
    uint32_t original = get_service(sm, "lm");
    ASSERT_NE(original, 0);
    ipc_response resp;
    ipc_request req = {.type = IPC_TYPE_CONTROL, .cmd = 2}; /* CloneCurrentObject */
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t plain_clone = resp.move_handles[0];
    req = (ipc_request){.type = IPC_TYPE_CONTROL, .cmd = 0}; /* ConvertCurrentObjectToDomain */
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    uint32_t root_id = resp.data[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .send_pid = 1}; /* OpenLogger */
    ASSERT_EQ(ipc_call(plain_clone, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    ASSERT_EQ(call(0x16, resp.move_handles[0], 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, plain_clone, 0, 0, 0).x[0], 0);

    uint32_t tag = 0;
    req = (ipc_request){.type = IPC_TYPE_CONTROL, .cmd = 4, .data = &tag, .data_size = sizeof(tag)};
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t domain_clone = resp.move_handles[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .send_pid = 1,
                        .domain = 1, .domain_cmd = 1, .object_id = root_id};
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    ASSERT_EQ(resp.num_objects, 1);
    uint32_t logger_id = resp.object_ids[0];

    ASSERT_EQ(call(0x16, original, 0, 0, 0).x[0], 0);
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 99,
                        .domain = 1, .domain_cmd = 1, .object_id = logger_id};
    ASSERT_EQ(ipc_call(domain_clone, &req, &resp), HOS_KERNEL_NOT_IMPLEMENTED);
    req.domain_cmd = 2;
    ASSERT_EQ(ipc_call(domain_clone, &req, &resp), 0);
    req.domain_cmd = 1;
    ASSERT_EQ(ipc_call(domain_clone, &req, &resp), HOS_KERNEL_NOT_FOUND);
    ASSERT_EQ(call(0x16, domain_clone, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

typedef struct close_probe {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    uint32_t session;
    uint32_t object_id;
    int entered, closed;
    uint64_t close_result;
    uint32_t lookup_after_close;
    atomic_uint destroys;
    unsigned destroys_during_request;
} close_probe;

static close_probe g_close_probe = {
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .changed = PTHREAD_COND_INITIALIZER,
};

static hos_result blocking_dispatch(hos_object *obj, hos_ipc_ctx *ctx) {
    static const hos_service_class child_class = {
        .name = "blocking-test-child",
        .dispatch = blocking_dispatch,
    };
    if (ctx->cmd) {
        return hos_ipc_unimplemented(obj, ctx);
    }
    close_probe *probe = obj->ctx;
    hos_ipc_blocking_begin();
    pthread_mutex_lock(&probe->lock);
    probe->entered = 1;
    pthread_cond_signal(&probe->changed);
    while (!probe->closed) {
        pthread_cond_wait(&probe->changed, &probe->lock);
    }
    pthread_mutex_unlock(&probe->lock);
    hos_ipc_blocking_end();
    if (probe->object_id) {
        return HOS_RESULT_SUCCESS;
    }
    /* A domain reply must still be able to allocate an ID after handle close. */
    hos_object *child = hos_ipc_object_new(&child_class, probe);
    return child ? hos_ipc_return_object(ctx, child) : HOS_KERNEL_OUT_OF_RESOURCE;
}

static void blocking_destroy(hos_object *obj) {
    close_probe *probe = obj->ctx;
    atomic_fetch_add(&probe->destroys, 1);
}

static void *close_during_request(void *arg) {
    close_probe *probe = arg;
    pthread_mutex_lock(&probe->lock);
    while (!probe->entered) {
        pthread_cond_wait(&probe->changed, &probe->lock);
    }
    if (probe->object_id) {
        ipc_request req = {.type = IPC_TYPE_REQUEST, .domain = 1, .domain_cmd = 2,
                           .object_id = probe->object_id};
        ipc_response resp;
        if (hos_cpu_adopt_current_thread()) {
            probe->close_result = ipc_call(probe->session, &req, &resp);
            req.domain_cmd = 1;
            req.cmd = 1;
            probe->lookup_after_close = ipc_call(probe->session, &req, &resp);
        } else {
            probe->close_result = HOS_KERNEL_OUT_OF_RESOURCE;
        }
    } else {
        probe->close_result = call(0x16, probe->session, 0, 0, 0).x[0];
    }
    probe->destroys_during_request = atomic_load(&probe->destroys);
    probe->closed = 1;
    pthread_cond_signal(&probe->changed);
    pthread_mutex_unlock(&probe->lock);
    return NULL;
}

TEST(ipc_close_during_request_defers_session_destruction) {
    static const hos_service_class service = {
        .name = "blocking-test",
        .dispatch = blocking_dispatch,
        .destroy = blocking_destroy,
    };
    init_once();
    ASSERT_EQ(hos_ipc_register_service("t:block", &service, &g_close_probe), 0);
    uint32_t sm = connect_sm();
    g_close_probe.session = get_service(sm, "t:block");
    ASSERT_NE(g_close_probe.session, 0);
    ipc_request req = {.type = IPC_TYPE_CONTROL, .cmd = 0}; /* ConvertCurrentObjectToDomain */
    ipc_response resp;
    ASSERT_EQ(ipc_call(g_close_probe.session, &req, &resp), 0);
    uint32_t root_id = resp.data[0];
    pthread_t closer;
    ASSERT_EQ(pthread_create(&closer, NULL, close_during_request, &g_close_probe), 0);

    req = (ipc_request){.type = IPC_TYPE_REQUEST, .domain = 1, .domain_cmd = 1, .object_id = root_id};
    uint32_t result = ipc_call(g_close_probe.session, &req, &resp);
    ASSERT_EQ(pthread_join(closer, NULL), 0);

    ASSERT_EQ(g_close_probe.close_result, 0);
    ASSERT_EQ(g_close_probe.destroys_during_request, 0);
    ASSERT_EQ(result, 0);
    ASSERT_EQ(resp.num_objects, 1);
    ASSERT_EQ(atomic_load(&g_close_probe.destroys), 1);
    ASSERT_EQ(ipc_call(g_close_probe.session, &req, &resp), HOS_KERNEL_INVALID_HANDLE);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

static hos_result open_blocking_child(hos_object *obj, hos_ipc_ctx *ctx) {
    static const hos_service_class child = {
        .name = "blocking-domain-child",
        .dispatch = blocking_dispatch,
        .destroy = blocking_destroy,
    };
    return hos_ipc_return_object(ctx, hos_ipc_object_new(&child, obj->ctx));
}

TEST(ipc_clone_can_close_an_object_while_another_clone_dispatches) {
    static const hos_service_class service = {.name = "blocking-domain", .dispatch = open_blocking_child};
    static close_probe probe = {.lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};
    init_once();
    ASSERT_EQ(hos_ipc_register_service("t:obj", &service, &probe), 0);
    uint32_t sm = connect_sm();
    uint32_t original = get_service(sm, "t:obj");
    ASSERT_NE(original, 0);
    ipc_response resp;
    ipc_request req = {.type = IPC_TYPE_CONTROL, .cmd = 0};
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    uint32_t root_id = resp.data[0];
    req.cmd = 2;
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t dispatcher = resp.move_handles[0];
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    probe.session = resp.move_handles[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .domain = 1, .domain_cmd = 1, .object_id = root_id};
    ASSERT_EQ(ipc_call(original, &req, &resp), 0);
    ASSERT_EQ(resp.num_objects, 1);
    probe.object_id = resp.object_ids[0];
    pthread_t closer;
    ASSERT_EQ(pthread_create(&closer, NULL, close_during_request, &probe), 0);

    req.object_id = probe.object_id;
    uint32_t result = ipc_call(dispatcher, &req, &resp);
    ASSERT_EQ(pthread_join(closer, NULL), 0);

    ASSERT_EQ(probe.close_result, 0);
    ASSERT_EQ(probe.lookup_after_close, HOS_KERNEL_NOT_FOUND);
    ASSERT_EQ(probe.destroys_during_request, 0);
    ASSERT_EQ(result, 0);
    ASSERT_EQ(atomic_load(&probe.destroys), 1);
    ASSERT_EQ(ipc_call(dispatcher, &req, &resp), HOS_KERNEL_NOT_FOUND);
    ASSERT_EQ(call(0x16, dispatcher, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, probe.session, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, original, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

typedef struct reply_probe {
    unsigned destroys;
    uint32_t source_handle, staged_copy;
} reply_probe;

static void destroy_reply_child(hos_object *obj) {
    reply_probe *probe = obj->ctx;
    probe->destroys++;
}

static hos_result reply_child_dispatch(hos_object *obj, hos_ipc_ctx *ctx) {
    return hos_ipc_unimplemented(obj, ctx);
}

static hos_result reply_probe_dispatch(hos_object *obj, hos_ipc_ctx *ctx) {
    static const hos_service_class child = {
        .name = "reply-child",
        .dispatch = reply_child_dispatch,
        .destroy = destroy_reply_child,
    };
    reply_probe *probe = obj->ctx;
    unsigned count = ctx->cmd == 1 ? 2 : 1;
    for (unsigned i = 0; i < count; i++) {
        hos_result r = hos_ipc_return_object(ctx, hos_ipc_object_new(&child, probe));
        if (HOS_FAILED(r)) {
            return r;
        }
    }
    if (ctx->cmd == 2) {
        probe->staged_copy = hos_ipc_copy_handle(probe->source_handle);
        if (!probe->staged_copy) {
            return HOS_KERNEL_OUT_OF_RESOURCE;
        }
        ctx->copy_handles[ctx->num_copy++] = probe->staged_copy;
        uint8_t oversized[HOS_IPC_OUT_MAX] = {0};
        hos_ipc_out_write(ctx, oversized, sizeof(oversized));
    }
    return HOS_RESULT_SUCCESS;
}

static const hos_service_class g_reply_probe_service = {.name = "reply-probe", .dispatch = reply_probe_dispatch};

TEST(ipc_failed_encoding_discards_unpublished_cmif_and_tipc_replies) {
    static reply_probe probe;
    init_once();
    ASSERT_EQ(hos_ipc_register_service("t:reply", &g_reply_probe_service, &probe), 0);
    uint32_t sm = connect_sm();
    uint32_t session = get_service(sm, "t:reply");
    ASSERT_NE(session, 0);
    hos_svc_regs event = call(0x45, 0, 0, 0, 0); /* CreateEvent */
    ASSERT_EQ(event.x[0], 0);
    probe.source_handle = (uint32_t)event.x[2];
    uint32_t *tls = hos_cpu_current_tls();
    const uint32_t types[] = {IPC_TYPE_REQUEST, IPC_TYPE_TIPC(2)};

    for (unsigned i = 0; i < sizeof(types) / sizeof(*types); i++) {
        ipc_request req = {.type = types[i], .cmd = 2};
        uint8_t request[0x100];
        ipc_write_request(tls, &req);
        memcpy(request, tls, sizeof(request));

        hos_svc_regs result = call(0x21, session, 0, 0, 0);

        ASSERT_EQ(result.x[0], HOS_KERNEL_OUT_OF_RANGE);
        ASSERT_MEM_EQ(tls, request, sizeof(request));
        ASSERT_EQ(probe.destroys, i + 1);
        ASSERT_NE(probe.staged_copy, 0);
        ASSERT_EQ(call(0x16, probe.staged_copy, 0, 0, 0).x[0], HOS_KERNEL_INVALID_HANDLE);
    }
    ASSERT_EQ(call(0x16, probe.source_handle, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, event.x[1], 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, session, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

TEST(ipc_domain_exhaustion_rolls_back_all_unpublished_ids) {
    static reply_probe probe;
    init_once();
    ASSERT_EQ(hos_ipc_register_service("t:space", &g_reply_probe_service, &probe), 0);
    uint32_t sm = connect_sm();
    uint32_t session = get_service(sm, "t:space");
    ASSERT_NE(session, 0);
    ipc_response resp;
    ipc_request req = {.type = IPC_TYPE_CONTROL, .cmd = 0};
    ASSERT_EQ(ipc_call(session, &req, &resp), 0);
    uint32_t root_id = resp.data[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .domain = 1, .domain_cmd = 1, .object_id = root_id};
    uint32_t last_id = 0;
    uint32_t result;
    while ((result = ipc_call(session, &req, &resp)) == 0) {
        ASSERT_EQ(resp.num_objects, 1);
        last_id = resp.object_ids[0];
    }
    ASSERT_EQ(result, HOS_KERNEL_OUT_OF_RESOURCE);
    ASSERT_NE(last_id, 0);
    req.domain_cmd = 2;
    req.object_id = last_id;
    ASSERT_EQ(ipc_call(session, &req, &resp), 0);
    unsigned destroys = probe.destroys;

    req.domain_cmd = 1;
    req.object_id = root_id;
    req.cmd = 1; /* Allocate two objects when only one slot is free. */
    result = ipc_call(session, &req, &resp);

    ASSERT_EQ(result, HOS_KERNEL_OUT_OF_RESOURCE);
    ASSERT_EQ(probe.destroys, destroys + 2);
    req.cmd = 0;
    ASSERT_EQ(ipc_call(session, &req, &resp), 0);
    ASSERT_EQ(resp.num_objects, 1);
    ASSERT_EQ(resp.object_ids[0], last_id);
    ASSERT_EQ(call(0x16, session, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

static void check_fsp_writer_exclusion(const char *host_path) {
    uint32_t sm = connect_sm();
    uint32_t fsp = get_service(sm, "fsp-srv");
    ASSERT_NE(fsp, 0);
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 18}; /* OpenSdCardFileSystem */
    ipc_response resp;
    ASSERT_EQ(ipc_call(fsp, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t fs = resp.move_handles[0];

    hos_svc_regs heap = call(0x01, 0, 0x200000, 0, 0);
    ASSERT_EQ(heap.x[0], 0);
    char *path = (char *)heap.x[1];
    memset(path, 0, 0x301);
    memcpy(path, "/data", sizeof("/data"));
    FILE *seed = fopen(host_path, "wb");
    ASSERT_TRUE(seed);
    ASSERT_TRUE(fputs("keep", seed) >= 0);
    ASSERT_EQ(fclose(seed), 0);

    uint32_t mode = 3; /* read and write */
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 8, .data = &mode, .data_size = sizeof(mode),
                        .x_buf = path, .x_size = 0x301};
    ASSERT_EQ(ipc_call(fs, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t writer = resp.move_handles[0];
    ASSERT_EQ(ipc_call(fs, &req, &resp), HOS_RESULT_MAKE(2, 7)); /* TargetLocked */
    ASSERT_EQ(resp.num_move, 0);
    struct {
        uint32_t options, pad;
        int64_t size;
    } create = {.size = 1};
    ipc_request create_req = {.type = IPC_TYPE_REQUEST, .cmd = 0, .data = &create,
                               .data_size = sizeof(create), .x_buf = path, .x_size = 0x301};
    ASSERT_EQ(ipc_call(fs, &create_req, &resp), HOS_RESULT_MAKE(2, 2)); /* PathAlreadyExists */
    ASSERT_EQ(call(0x16, writer, 0, 0, 0).x[0], 0);
    ASSERT_EQ(ipc_call(fs, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    ASSERT_EQ(call(0x16, resp.move_handles[0], 0, 0, 0).x[0], 0);

    char contents[sizeof("keep")] = {0};
    FILE *readback = fopen(host_path, "rb");
    ASSERT_TRUE(readback);
    ASSERT_TRUE(fgets(contents, sizeof(contents), readback));
    ASSERT_EQ(fclose(readback), 0);
    ASSERT_STR_EQ(contents, "keep");
    ASSERT_EQ(call(0x16, fs, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, fsp, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

TEST(ipc_fsp_excludes_second_writer_until_close) {
    init_once();
    char directory[] = "/tmp/s2pc-fsp-writer-XXXXXX";
    ASSERT_TRUE(mkdtemp(directory));
    char host_path[sizeof(directory) + sizeof("/data")];
    snprintf(host_path, sizeof(host_path), "%s/data", directory);
    const char *previous = getenv("HOS_SDMC");
    char *saved = previous ? strdup(previous) : NULL;
    ASSERT_TRUE(!previous || saved);

    int configured = setenv("HOS_SDMC", directory, 1);
    if (configured == 0) {
        check_fsp_writer_exclusion(host_path);
    }
    int restored = saved ? setenv("HOS_SDMC", saved, 1) : unsetenv("HOS_SDMC");
    free(saved);
    int removed_file = unlink(host_path) == 0 || errno == ENOENT;
    int removed_directory = rmdir(directory);
    ASSERT_EQ(restored, 0);
    ASSERT_EQ(configured, 0);
    ASSERT_TRUE(removed_file);
    ASSERT_EQ(removed_directory, 0);
}

/* The services a save manager or a launcher asks for on a console with nothing
 * installed: the system account service, the application manager, play data. */
TEST(ipc_account_ns_pdm) {
    init_once();
    uint32_t sm = connect_sm();
    ipc_response resp;

    uint32_t acc = get_service(sm, "acc:su");
    ASSERT_TRUE(acc != 0);
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 0}; /* GetUserCount */
    ASSERT_EQ(ipc_call(acc, &req, &resp), 0);
    ASSERT_EQ((int32_t)resp.data[0], 1);
    ASSERT_EQ(call(0x16, acc, 0, 0, 0).x[0], 0);

    uint32_t ns = get_service(sm, "ns:am2");
    ASSERT_TRUE(ns != 0);
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 7996}; /* GetApplicationManagerInterface */
    ASSERT_EQ(ipc_call(ns, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t am = resp.move_handles[0];
    hos_svc_regs hr = call(0x01, 0, 0x200000, 0, 0); /* a 39-bit buffer for the records */
    ASSERT_EQ(hr.x[0], 0);
    int32_t offset = 0;
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 0, /* ListApplicationRecord */
                        .data = &offset,
                        .data_size = 4,
                        .b_buf = (void *)hr.x[1],
                        .b_size = 0x100};
    ASSERT_EQ(ipc_call(am, &req, &resp), 0);
    ASSERT_EQ((int32_t)resp.data[0], 0);
    uint32_t storage = 5; /* SdCard */
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 47, .data = &storage, .data_size = 4};
    ASSERT_EQ(ipc_call(am, &req, &resp), 0); /* GetTotalSpaceSize */
    int64_t total;
    memcpy(&total, resp.data, 8);
    ASSERT_TRUE(total > 0);
    ASSERT_EQ(call(0x16, am, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, ns, 0, 0, 0).x[0], 0);

    uint32_t pdm = get_service(sm, "pdm:qry");
    ASSERT_TRUE(pdm != 0);
    uint64_t id = 0x0100000000010000ull;
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 4, .data = &id, .data_size = 8};
    ASSERT_EQ(ipc_call(pdm, &req, &resp), 0); /* QueryPlayStatisticsByApplicationId */
    ASSERT_EQ(resp.data_words, 0x28 / 4);
    uint64_t echoed;
    memcpy(&echoed, resp.data, 8);
    ASSERT_EQ(echoed, id);
    ASSERT_EQ(resp.data[0x24 / 4], 0); /* total_launches, the last word */
    ASSERT_EQ(call(0x16, pdm, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

/* The shared font: a shared memory handle, a loaded state and one font per type
 * (its size depends on whether the host has a TrueType font to serve). */
TEST(ipc_pl_shared_font) {
    init_once();
    uint32_t sm = connect_sm();
    uint32_t pl = get_service(sm, "pl:u");
    ASSERT_TRUE(pl != 0);
    ipc_response resp;
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 4}; /* GetSharedMemoryNativeHandle */
    ASSERT_EQ(ipc_call(pl, &req, &resp), 0);
    ASSERT_EQ(resp.num_copy, 1);
    ASSERT_TRUE(resp.copy_handles[0] != 0);
    uint32_t type = 0;
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .data = &type, .data_size = 4};
    ASSERT_EQ(ipc_call(pl, &req, &resp), 0); /* RequestLoad */
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 1, .data = &type, .data_size = 4};
    ASSERT_EQ(ipc_call(pl, &req, &resp), 0); /* GetLoadState */
    uint32_t loaded = resp.data[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 2, .data = &type, .data_size = 4};
    uint32_t rc = ipc_call(pl, &req, &resp); /* GetSize */
    uint32_t size = 0;
    if (loaded) { /* the host has a font: a real size and offset 0 */
        ASSERT_EQ(rc, 0);
        size = resp.data[0];
        ASSERT_TRUE(size > 0 && size < 0x1100000);
        req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 3, .data = &type, .data_size = 4};
        ASSERT_EQ(ipc_call(pl, &req, &resp), 0); /* GetSharedMemoryAddressOffset */
        ASSERT_EQ(resp.data[0], 0);
    } else { /* no font: the size is an error, not a zero-length font */
        ASSERT_TRUE(rc != 0);
    }
    hos_svc_regs hr = call(0x01, 0, 0x200000, 0, 0);
    ASSERT_EQ(hr.x[0], 0);
    uint32_t *types = (uint32_t *)hr.x[1];
    uint64_t lang = 0;
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 5, /* GetSharedFontInOrderOfPriority */
                        .data = &lang,
                        .data_size = 8,
                        .b_buf = types,
                        .b_size = 6 * 4};
    ASSERT_EQ(ipc_call(pl, &req, &resp), 0);
    ASSERT_EQ(resp.data[0] & 0xFF, 1);
    ASSERT_EQ(resp.data[1], size ? 6u : 0u);
    if (size) {
        ASSERT_EQ(types[5], 5);
    }
    ASSERT_EQ(call(0x16, pl, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

/* The built-in storage is an empty partition and there is no save data to list. */
TEST(ipc_fsp_bis_and_save_info) {
    init_once();
    uint32_t sm = connect_sm();
    uint32_t fsp = get_service(sm, "fsp-srv");
    ASSERT_TRUE(fsp != 0);
    ipc_response resp;
    hos_svc_regs hr = call(0x01, 0, 0x200000, 0, 0); /* 39-bit buffers for the paths */
    ASSERT_EQ(hr.x[0], 0);
    char *path = (char *)hr.x[1];
    memset(path, 0, 0x301);
    path[0] = '/';

    uint32_t partition = 30; /* User */
    ipc_request req = {.type = IPC_TYPE_REQUEST,
                       .cmd = 11, /* OpenBisFileSystem */
                       .data = &partition,
                       .data_size = 4,
                       .x_buf = path,
                       .x_size = 0x301};
    ASSERT_EQ(ipc_call(fsp, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t fs = resp.move_handles[0];
    uint32_t mode = 3; /* directories and files */
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 9, /* OpenDirectory */
                        .data = &mode,
                        .data_size = 4,
                        .x_buf = path,
                        .x_size = 0x301};
    ASSERT_EQ(ipc_call(fs, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t dir = resp.move_handles[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 1}; /* GetEntryCount */
    ASSERT_EQ(ipc_call(dir, &req, &resp), 0);
    int64_t count;
    memcpy(&count, resp.data, 8);
    ASSERT_EQ(count, 0);
    ASSERT_EQ(call(0x16, dir, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, fs, 0, 0, 0).x[0], 0);

    uint32_t space = 1; /* User */
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 61, .data = &space, .data_size = 4};
    ASSERT_EQ(ipc_call(fsp, &req, &resp), 0); /* OpenSaveDataInfoReaderBySaveDataSpaceId */
    ASSERT_EQ(resp.num_move, 1);
    uint32_t reader = resp.move_handles[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .b_buf = path, .b_size = 0x100};
    ASSERT_EQ(ipc_call(reader, &req, &resp), 0); /* ReadSaveDataInfo */
    memcpy(&count, resp.data, 8);
    ASSERT_EQ(count, 0);
    ASSERT_EQ(call(0x16, reader, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, fsp, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

static void wr32_at(uint8_t *p, size_t off, uint32_t v) {
    memcpy(p + off, &v, 4);
}

/* The audio renderer keeps time: its event ticks, pools attach, a queued wave
 * buffer is consumed once its samples have played at the voice's rate. */
TEST(ipc_audren_silent_renderer) {
    init_once();
    uint32_t sm = connect_sm();
    uint32_t mgr = get_service(sm, "audren:u");
    ASSERT_TRUE(mgr != 0);
    ipc_response resp;
    /* AudioRendererParameter: 48 kHz, 240 samples, 2 mix buffers, 0 submixes, 1 voice,
     * 1 sink, 0 effects, ..., revision REV5 */
    uint32_t param[13] = {48000, 240, 2, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0x35564552};
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 1, .data = param, .data_size = 52};
    ASSERT_EQ(ipc_call(mgr, &req, &resp), 0); /* GetWorkBufferSize */
    uint64_t work;
    memcpy(&work, resp.data, 8);
    ASSERT_TRUE(work > 0);
    struct {
        uint32_t param[13];
        uint32_t pad;
        uint64_t work_size;
        uint64_t aruid;
    } open = {{0}, 0, work, 0};
    memcpy(open.param, param, sizeof(param));
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 0, /* OpenAudioRenderer */
                        .send_pid = 1,
                        .data = &open,
                        .data_size = sizeof(open)};
    open.param[4] = 1024; /* more voices than the renderer has: refused, not truncated */
    ASSERT_TRUE(ipc_call(mgr, &req, &resp) != 0);
    open.param[4] = 1;
    ASSERT_EQ(ipc_call(mgr, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t ren = resp.move_handles[0];

    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0}; /* GetSampleRate */
    ASSERT_EQ(ipc_call(ren, &req, &resp), 0);
    ASSERT_EQ(resp.data[0], 48000);
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 7}; /* QuerySystemEvent */
    ASSERT_EQ(ipc_call(ren, &req, &resp), 0);
    ASSERT_EQ(resp.num_copy, 1);
    uint32_t event = resp.copy_handles[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 5}; /* Start */
    ASSERT_EQ(ipc_call(ren, &req, &resp), 0);
    hos_svc_regs hr = call(0x01, 0, 0x200000, 0, 0);
    ASSERT_EQ(hr.x[0], 0);
    uint8_t *heap = (uint8_t *)hr.x[1];
    uint32_t *handles = (uint32_t *)heap;
    handles[0] = event;
    hr = call(0x18, 0, (uint64_t)handles, 1, 200000000); /* the frame timer ticks within 200 ms */
    ASSERT_EQ(hr.x[0], 0);

    /* One update request: header, behaviour, 1 pool asking to attach, 1 channel, 1 voice
     * playing one 240-sample buffer, 1 mix, 1 sink, perf. */
    uint8_t *in = heap + 0x1000;
    size_t in_size = 0x40 + 0x10 + 0x20 + 0x70 + 0x170 + 0x930 + 0x140 + 0x10;
    memset(in, 0, in_size);
    wr32_at(in, 4, 0x10);   /* behavior_sz */
    wr32_at(in, 8, 0x20);   /* mempools_sz */
    wr32_at(in, 12, 0x170); /* voices_sz */
    wr32_at(in, 16, 0x70);  /* channels_sz */
    wr32_at(in, 24, 0x930); /* mixes_sz */
    wr32_at(in, 28, 0x140); /* sinks_sz */
    wr32_at(in, 32, 0x10);  /* perfmgr_sz */
    wr32_at(in, 60, (uint32_t)in_size);
    uint8_t *pool = in + 0x40 + 0x10;
    wr32_at(pool, 16, 4); /* RequestAttach */
    uint8_t *voice = pool + 0x20 + 0x70;
    voice[8] = 1;  /* is_new */
    voice[9] = 1;  /* is_used */
    voice[10] = 0; /* Started */
    wr32_at(voice, 12, 48000);
    wr32_at(voice, 0x3C, 1);          /* one wave buffer at head 0 */
    wr32_at(voice + 0x60, 0x14, 240); /* end_sample_offset */
    uint8_t *out = in + 0x2000;
    size_t out_size = 0x40 + 0x10 + 0x10 + 0x20 + 0x10 + 0xB0;
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 4, /* RequestUpdate */
                        .b_buf = out,
                        .b_size = out_size,
                        .a_buf = in,
                        .a_size = in_size};
    ASSERT_EQ(ipc_call(ren, &req, &resp), 0);
    uint32_t v;
    memcpy(&v, out + 8, 4);
    ASSERT_EQ(v, 0x10); /* mempools_sz */
    memcpy(&v, out + 12, 4);
    ASSERT_EQ(v, 0x10); /* voices_sz */
    memcpy(&v, out + 0x40, 4);
    ASSERT_EQ(v, 5); /* the pool is Attached */
    memcpy(&v, out + 0x50 + 8, 4);
    ASSERT_EQ(v, 0); /* nothing consumed on the update that queued it */
    voice[8] = 0;
    call(0x0B, 20000000, 0, 0, 0); /* sleep 20 ms: 960 samples at 48 kHz */
    ASSERT_EQ(ipc_call(ren, &req, &resp), 0);
    memcpy(&v, out + 0x50 + 8, 4);
    ASSERT_EQ(v, 1); /* the 240-sample buffer has played */
    uint64_t played;
    memcpy(&played, out + 0x50, 8);
    ASSERT_EQ(played, 240);

    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 6}; /* Stop */
    ASSERT_EQ(ipc_call(ren, &req, &resp), 0);
    ASSERT_EQ(call(0x16, event, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, ren, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, mgr, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

static uint32_t be32_at(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

/* Name resolution over the host resolver: localhost packs as one IPv4 result in
 * nnSdk's big-endian addrinfo format; an empty lookup fails with EAI_NONAME. */
TEST(ipc_sfdnsres_getaddrinfo) {
    init_once();
    uint32_t sm = connect_sm();
    uint32_t dns = get_service(sm, "sfdnsres");
    ASSERT_TRUE(dns != 0);
    hos_svc_regs hr = call(0x01, 0, 0x200000, 0, 0);
    ASSERT_EQ(hr.x[0], 0);
    uint8_t *heap = (uint8_t *)hr.x[1];
    char *host = (char *)heap;
    strcpy(host, "localhost");
    uint8_t *out = heap + 0x1000;
    memset(out, 0, 0x400);
    struct {
        uint32_t use_nsd;
        uint32_t cancel_handle;
        uint64_t pid_placeholder;
    } in = {0, 0, 0};
    ipc_response resp;
    ipc_request req = {.type = IPC_TYPE_REQUEST,
                       .cmd = 6, /* GetAddrInfoRequest */
                       .send_pid = 1,
                       .data = &in,
                       .data_size = sizeof(in),
                       .a_buf = host,
                       .a_size = strlen(host) + 1,
                       .b_buf = out,
                       .b_size = 0x400};
    ASSERT_EQ(ipc_call(dns, &req, &resp), 0);
    ASSERT_EQ((int32_t)resp.data[1], 0); /* ret */
    uint32_t size = resp.data[2];
    ASSERT_TRUE(size >= 44);
    ASSERT_EQ(be32_at(out), 0xBEEFCAFEu);
    ASSERT_EQ(be32_at(out + 8), 2);   /* AF_INET */
    ASSERT_EQ(be32_at(out + 20), 16); /* sockaddr_in */
    ASSERT_EQ(out[24], 16);
    ASSERT_EQ(out[25], 2);
    ASSERT_EQ(out[28], 1); /* 127.0.0.1, byte-reversed as libnx expects */
    ASSERT_EQ(out[31], 127);
    ASSERT_EQ(be32_at(out + size - 4), 0); /* terminator */

    /* No host and no service: the resolver fails at once with EAI_NONAME, whatever
     * the DNS situation of the machine running the tests. */
    host[0] = '\0';
    req.a_size = 1;
    ASSERT_EQ(ipc_call(dns, &req, &resp), 0);
    ASSERT_EQ((int32_t)resp.data[1], 8); /* EAI_NONAME */
    ASSERT_EQ(call(0x16, dns, 0, 0, 0).x[0], 0);

    /* ssl: a context and a connection exist, the handshake fails cleanly. */
    uint32_t ssl = get_service(sm, "ssl");
    ASSERT_TRUE(ssl != 0);
    struct {
        uint32_t version;
        uint32_t pad;
        uint64_t pid_placeholder;
    } create = {0, 0, 0};
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 0, /* CreateContext */
                        .send_pid = 1,
                        .data = &create,
                        .data_size = sizeof(create)};
    ASSERT_EQ(ipc_call(ssl, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t sslctx = resp.move_handles[0];
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 2}; /* CreateConnection */
    ASSERT_EQ(ipc_call(sslctx, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t conn = resp.move_handles[0];
    int32_t fd = 3;
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .data = &fd, .data_size = 4};
    ASSERT_EQ(ipc_call(conn, &req, &resp), 0); /* SetSocketDescriptor */
    ASSERT_EQ((int32_t)resp.data[0], 3);
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 8}; /* DoHandshake */
    ASSERT_EQ(ipc_call(conn, &req, &resp), HOS_RESULT_MAKE(123, 1500));
    ASSERT_EQ(call(0x16, conn, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sslctx, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, ssl, 0, 0, 0).x[0], 0);

    /* csrng fills the buffer with something other than zeros. */
    uint32_t rng = get_service(sm, "csrng");
    ASSERT_TRUE(rng != 0);
    memset(out, 0, 32);
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .b_buf = out, .b_size = 32};
    ASSERT_EQ(ipc_call(rng, &req, &resp), 0);
    int nonzero = 0;
    for (int i = 0; i < 32; i++) {
        nonzero |= out[i];
    }
    ASSERT_TRUE(nonzero != 0);
    ASSERT_EQ(call(0x16, rng, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

static size_t make_log_packet(uint8_t *out, const char *text) {
    size_t n = strlen(text);
    memset(out, 0, 0x18);
    out[0x10] = 3;
    out[0x12] = 1;
    uint32_t payload = (uint32_t)(2 + n);
    memcpy(out + 0x14, &payload, 4);
    out[0x18] = 2;
    out[0x19] = (uint8_t)n;
    memcpy(out + 0x1A, text, n);
    return 0x1A + n;
}

TEST(ipc_lm_session_and_domain) {
    init_once();
    uint32_t sm = connect_sm();
    ipc_response resp;
    uint64_t name = service_name("lm");
    ipc_request req = {.type = IPC_TYPE_REQUEST, .cmd = 1, .data = &name, .data_size = 8};
    ASSERT_EQ(ipc_call(sm, &req, &resp), 0);
    uint32_t lm = resp.move_handles[0];

    /* plain session */
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .send_pid = 1};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    uint32_t logger = resp.move_handles[0];

    /* HIPC descriptors carry 39-bit addresses. Under qemu-user this test binary
     * and its stack live above that, so the packet goes in the HOS heap. */
    hos_svc_regs hr = call(0x01, 0, 0x200000, 0, 0);
    ASSERT_EQ(hr.x[0], 0);
    uint8_t *packet = (uint8_t *)hr.x[1];
    size_t len = make_log_packet(packet, "from test_ipc");
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 0, .a_buf = packet, .a_size = len};
    ASSERT_EQ(ipc_call(logger, &req, &resp), 0);
    req = (ipc_request){.type = IPC_TYPE_REQUEST, .cmd = 99};
    ASSERT_EQ(ipc_call(logger, &req, &resp), HOS_KERNEL_NOT_IMPLEMENTED);
    ASSERT_EQ(call(0x16, logger, 0, 0, 0).x[0], 0);

    /* control: pointer buffer size */
    req = (ipc_request){.type = IPC_TYPE_CONTROL, .cmd = 3};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);
    ASSERT_EQ(resp.data[0], 0x8000);

    /* domain */
    req = (ipc_request){.type = IPC_TYPE_CONTROL, .cmd = 0};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);
    ASSERT_EQ(resp.data[0], 1);
    req = (ipc_request){.type = IPC_TYPE_CONTROL, .cmd = 0};
    ASSERT_EQ(ipc_call(lm, &req, &resp), HOS_KERNEL_INVALID_STATE);

    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 0,
                        .send_pid = 1,
                        .domain = 1,
                        .domain_cmd = 1,
                        .object_id = 1};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);
    ASSERT_EQ(resp.num_objects, 1);
    ASSERT_EQ(resp.object_ids[0], 2);
    ASSERT_EQ(resp.num_move, 0);

    len = make_log_packet(packet, "from test_ipc (domain)");
    req = (ipc_request){.type = IPC_TYPE_REQUEST,
                        .cmd = 0,
                        .a_buf = packet,
                        .a_size = len,
                        .domain = 1,
                        .domain_cmd = 1,
                        .object_id = 2};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);

    req = (ipc_request){.type = IPC_TYPE_REQUEST, .domain = 1, .domain_cmd = 1, .object_id = 7};
    ASSERT_EQ(ipc_call(lm, &req, &resp), HOS_KERNEL_NOT_FOUND);

    req = (ipc_request){.type = IPC_TYPE_REQUEST, .domain = 1, .domain_cmd = 2, .object_id = 2};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);

    /* CopyFromCurrentDomain hands out a session for the root object */
    uint32_t id = 1;
    req = (ipc_request){.type = IPC_TYPE_CONTROL, .cmd = 1, .data = &id, .data_size = 4};
    ASSERT_EQ(ipc_call(lm, &req, &resp), 0);
    ASSERT_EQ(resp.num_move, 1);
    ASSERT_EQ(call(0x16, resp.move_handles[0], 0, 0, 0).x[0], 0);

    ASSERT_EQ(call(0x16, lm, 0, 0, 0).x[0], 0);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}

TEST(ipc_malformed_messages) {
    init_once();
    uint32_t sm = connect_sm();
    uint32_t *tls = hos_cpu_current_tls();
    memset(tls, 0, 0x100);
    tls[0] = IPC_TYPE_REQUEST | (9u << 20); /* 9 A descriptors: too many */
    hos_svc_regs r = call(0x21, sm, 0, 0, 0);
    ASSERT_EQ(r.x[0], HOS_KERNEL_INVALID_COMBINATION);

    memset(tls, 0, 0x100);
    tls[0] = IPC_TYPE_REQUEST;
    tls[1] = 8; /* raw data without SFCI */
    r = call(0x21, sm, 0, 0, 0);
    ASSERT_EQ(r.x[0], HOS_KERNEL_INVALID_COMBINATION);

    memset(tls, 0, 0x100);
    tls[0] = IPC_TYPE_CLOSE;
    r = call(0x21, sm, 0, 0, 0);
    ASSERT_EQ(r.x[0], HOS_KERNEL_SESSION_CLOSED);
    ASSERT_EQ(call(0x16, sm, 0, 0, 0).x[0], 0);
}
