// HIPC/CMIF message handling for HLE services.
#pragma once
#include "kernel.h"

typedef struct {
    uint64_t addr, size;
} IpcBuf;

// HIPC encodes the X/A/B/C descriptor counts and the copy/move handle counts in 4-bit
// fields (0-15 per message); CMIF allows at most 8 objects in a domain message. The
// parsers check the complete layout against the command buffer, and the arrays are sized
// for the protocol maximum so a valid message is never truncated.
#define IPC_MAX_DESCRIPTORS 15   // 4-bit count: 0-15
#define IPC_MAX_HANDLES 15       // 4-bit count: 0-15
#define IPC_MAX_OBJECTS 8        // CMIF domain message limit
#define IPC_DOMAIN_SLOTS 256     // u32 object id in a domain message
#define IPC_MAX_MESSAGE_SIZE 0x2000  // largest HIPC command buffer the HLE will parse/reply to
#define IPC_RESULT_INVALID_REQUEST 0xE401  // malformed IPC message / invalid request layout

typedef struct IpcReq {
    uint32_t type;      // 4 = request, 5 = control, 2 = close, 6/7 = with context
    uint32_t cmd;
    const uint8_t *data;  // payload after the SFCI header
    uint32_t data_size;
    uint64_t pid;
    uint32_t copy_handles[IPC_MAX_HANDLES], move_handles[IPC_MAX_HANDLES];
    int ncopy, nmove;
    IpcBuf x[IPC_MAX_DESCRIPTORS], a[IPC_MAX_DESCRIPTORS], b[IPC_MAX_DESCRIPTORS], c[IPC_MAX_DESCRIPTORS],
        w[IPC_MAX_DESCRIPTORS];
    int nx, na, nb, nc, nw;
    uint32_t domain_obj;  // 0 if not a domain message
    uint32_t domain_in_objs[IPC_MAX_OBJECTS];
    int ndomain_in;
} IpcReq;

typedef struct Service Service;
typedef struct Domain Domain;

typedef struct IpcResp {
    uint32_t result;
    uint8_t data[0x200];
    uint32_t data_size;
    uint32_t copy_handles[IPC_MAX_HANDLES], move_handles[IPC_MAX_HANDLES];
    int ncopy, nmove;
    Service *objects[IPC_MAX_OBJECTS];  // new service objects to return (move handle or domain object)
    int nobjects;
    Domain *object_domain;  // sessions for these objects share this domain (CloneCurrentObject)
} IpcResp;

typedef void (*ServiceHandler)(Service *s, IpcReq *req, IpcResp *resp);

struct Service {
    const char *name;
    ServiceHandler handler;
    void *state;
    int refs;                      // sessions + domain slots holding it
    void (*on_close)(Service *s);  // optional: the last of them closed (stop threads, free state)
};

struct Domain {
    Service *objs[IPC_DOMAIN_SLOTS];
};

typedef struct {
    KObject obj;
    Service *svc;
    Domain *domain;  // shared by clones of a domain session
} KSession;

// payload helpers
#define IN(type, off) (*(const type *)(req->data + (off)))
#define OUT(type, off) (*(type *)(resp->data + (off)))
static inline void resp_size(IpcResp *resp, uint32_t n) { if (n > resp->data_size) resp->data_size = n; }
// Fixed-size command input: handlers use this before reading fields from req->data.
static inline bool req_has_data(const IpcReq *req, uint32_t n) { return req->data_size >= n; }

// Buffers may be sent as a pair (auto-select): use whichever one is non-empty.
static inline IpcBuf *out_buf(IpcReq *req, int i) {
    if (i < req->nb && req->b[i].size) return &req->b[i];
    if (i < req->nc && req->c[i].size) return &req->c[i];
    return i < req->nb ? &req->b[i] : i < req->nc ? &req->c[i] : NULL;
}
static inline IpcBuf *in_buf(IpcReq *req, int i) {
    if (i < req->na && req->a[i].size) return &req->a[i];
    if (i < req->nx && req->x[i].size) return &req->x[i];
    return i < req->na ? &req->a[i] : i < req->nx ? &req->x[i] : NULL;
}

Service *service_new(const char *name, ServiceHandler h, void *state);
Service *service_lookup(const char *name);  // from the registry (services/*.c)
void ipc_return_object(IpcResp *resp, Service *s);

typedef struct { const char *name; ServiceHandler handler; } ServiceDef;
#ifdef __APPLE__
#define SERVICE_SECTION "__DATA,__services"
#elif defined(__linux__)
#define SERVICE_SECTION "services"
#else
#define SERVICE_SECTION ".svc$m"  // between the .svc$a / .svc$z markers in runtime/ipc.c
#endif
#define SERVICE(sname, fn)                                                                  \
    static void fn(Service *s, IpcReq *req, IpcResp *resp);                                 \
    __attribute__((used, section(SERVICE_SECTION))) static const ServiceDef                 \
        HLE_CAT(svc_def_, __LINE__) = {sname, fn};                                          \
    static void fn(Service *s, IpcReq *req, IpcResp *resp)
