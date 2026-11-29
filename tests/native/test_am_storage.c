// IStorageAccessor range checks (runtime/services/am.c): a negative or past-the-end offset and a missing buffer
// descriptor return AM_INVALID_STORAGE_OFFSET instead of copying before/after the storage or wrapping the copy length;
// offset == size is a valid zero-length operation.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../runtime/services/am.c"

void rt_logf(const char *fmt, ...) { (void)fmt; }
void diag_unimplemented(const char *kind, const char *fmt, ...) { (void)kind; (void)fmt; }
pthread_mutex_t g_klock = PTHREAD_MUTEX_INITIALIZER;
KEvent *kernel_create_event_pair(uint32_t *w, uint32_t *r) { (void)w; (void)r; return NULL; }
void kernel_signal(KObject *o) { (void)o; }
Service *service_new(const char *name, ServiceHandler h, void *state) {
    (void)name; (void)h; (void)state; return NULL;
}
void ipc_return_object(IpcResp *resp, Service *s) { (void)resp; (void)s; }
const char *settings_language(void) { return "en-US"; }
const uint8_t g_user_id[16];

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

// Storage with guard bytes on both sides: a write outside [data, data + size) changes a canary.
static struct {
    uint8_t before[8];
    uint8_t data[16];
    uint8_t after[8];
} g;

static void reset_storage(void) {
    memset(&g, 0x11, sizeof g);
    memset(g.data, 0x22, sizeof g.data);
}

static bool canaries_intact(void) {
    for (size_t i = 0; i < sizeof g.before; i++) if (g.before[i] != 0x11) return false;
    for (size_t i = 0; i < sizeof g.after; i++) if (g.after[i] != 0x11) return false;
    return true;
}

static uint32_t accessor(uint32_t cmd, int64_t off, IpcBuf *buf, bool out) {
    uint8_t data[8];
    memcpy(data, &off, sizeof off);
    IpcReq req = {0};
    req.cmd = cmd;
    req.data = data;
    if (out) {
        if (buf) req.b[0] = *buf, req.nb = 1;
    } else if (buf) {
        req.a[0] = *buf, req.na = 1;
    }
    IpcResp resp = {0};
    AmStorage st = {.data = g.data, .size = sizeof g.data};
    Service svc = {.name = "IStorageAccessor", .state = &st};
    storage_accessor(&svc, &req, &resp);
    return resp.result;
}

int main(void) {
    uint8_t src[16], dst[16];

    // Within bounds: only the requested range is copied.
    reset_storage();
    memset(src, 0xAB, sizeof src);
    IpcBuf a = {(uint64_t)(uintptr_t)src, 4};
    CHECK(accessor(10, 3, &a, false) == 0);
    CHECK(g.data[2] == 0x22 && g.data[3] == 0xAB && g.data[6] == 0xAB && g.data[7] == 0x22);
    CHECK(canaries_intact());

    // A successful in-range read copies exactly the requested bytes.
    reset_storage();
    for (size_t i = 0; i < sizeof g.data; i++) g.data[i] = (uint8_t)(i + 1);
    memset(dst, 0xEE, sizeof dst);
    IpcBuf b = {(uint64_t)(uintptr_t)dst, 8};
    CHECK(accessor(11, 2, &b, true) == 0);
    CHECK(memcmp(dst, g.data + 2, 8) == 0);
    for (size_t i = 8; i < sizeof dst; i++) CHECK(dst[i] == 0xEE);

    // A write that runs past the end is clamped to the storage size.
    reset_storage();
    a.size = sizeof src;
    CHECK(accessor(10, 14, &a, false) == 0);
    CHECK(g.data[14] == 0xAB && g.data[15] == 0xAB);
    CHECK(canaries_intact());

    // A read that runs past the end is clamped too.
    reset_storage();
    for (size_t i = 0; i < sizeof g.data; i++) g.data[i] = (uint8_t)(i + 1);
    memset(dst, 0xEE, sizeof dst);
    b.size = 8;
    CHECK(accessor(11, 13, &b, true) == 0);
    CHECK(memcmp(dst, g.data + 13, 3) == 0);
    for (size_t i = 3; i < sizeof dst; i++) CHECK(dst[i] == 0xEE);
    CHECK(canaries_intact());

    // offset == size is a valid zero-length operation.
    reset_storage();
    a.size = 4;
    CHECK(accessor(10, (int64_t)sizeof g.data, &a, false) == 0);
    CHECK(canaries_intact());
    for (size_t i = 0; i < sizeof g.data; i++) CHECK(g.data[i] == 0x22);
    memset(dst, 0xEE, sizeof dst);
    b.size = sizeof dst;
    CHECK(accessor(11, (int64_t)sizeof g.data, &b, true) == 0);
    for (size_t i = 0; i < sizeof dst; i++) CHECK(dst[i] == 0xEE);

    // Negative offset: an error, and neither write nor read touches anything.
    reset_storage();
    memset(dst, 0xEE, sizeof dst);
    a.size = 4;
    CHECK(accessor(10, -4, &a, false) == AM_INVALID_STORAGE_OFFSET);
    CHECK(canaries_intact());
    for (size_t i = 0; i < sizeof g.data; i++) CHECK(g.data[i] == 0x22);
    b.size = sizeof dst;
    CHECK(accessor(11, -4, &b, true) == AM_INVALID_STORAGE_OFFSET);
    for (size_t i = 0; i < sizeof dst; i++) CHECK(dst[i] == 0xEE);

    // Past-the-end offset: an error, no copy (the old size - offset wrapped to a huge length).
    CHECK(accessor(10, (int64_t)sizeof g.data + 4, &a, false) == AM_INVALID_STORAGE_OFFSET);
    CHECK(canaries_intact());
    for (size_t i = 0; i < sizeof g.data; i++) CHECK(g.data[i] == 0x22);
    CHECK(accessor(11, (int64_t)sizeof g.data + 4, &b, true) == AM_INVALID_STORAGE_OFFSET);
    for (size_t i = 0; i < sizeof dst; i++) CHECK(dst[i] == 0xEE);

    // Missing descriptor: an error, no dereference.
    CHECK(accessor(10, 0, NULL, false) == AM_INVALID_STORAGE_OFFSET);
    CHECK(accessor(11, 0, NULL, true) == AM_INVALID_STORAGE_OFFSET);
    CHECK(canaries_intact());
    for (size_t i = 0; i < sizeof g.data; i++) CHECK(g.data[i] == 0x22);

    printf(fails ? "test_am_storage: %d failures\n" : "test_am_storage: OK\n", fails);
    return fails != 0;
}
