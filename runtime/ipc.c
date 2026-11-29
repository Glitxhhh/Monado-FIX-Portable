// IPC message parsing/serialization and session management.
#include "diag/diag.h"
#include <stdlib.h>
#include <string.h>

#include "hle.h"
#include "ipc.h"

_Static_assert(IPC_MAX_DESCRIPTORS >= 0xF, "HIPC descriptor counts are 4-bit");
_Static_assert(IPC_MAX_HANDLES >= 0xF, "HIPC handle counts are 4-bit");

#ifdef __APPLE__
extern const ServiceDef __start_services[] __asm__("section$start$__DATA$__services");
extern const ServiceDef __stop_services[] __asm__("section$end$__DATA$__services");
#elif defined(__linux__)
extern const ServiceDef __start_services[], __stop_services[];  // (ELF: defined by the linker)
#else
// PE/COFF: .svc$a < .svc$m (entries, ipc.h) < .svc$z (the linker sorts by the text after '$')
__attribute__((section(".svc$a"), used)) static const ServiceDef __start_services[1];
__attribute__((section(".svc$z"), used)) static const ServiceDef __stop_services[1];
#endif

static uint16_t rd16(const void *p) { uint16_t v; memcpy(&v, p, sizeof v); return v; }
static uint32_t rd32(const void *p) { uint32_t v; memcpy(&v, p, sizeof v); return v; }
static uint64_t rd64(const void *p) { uint64_t v; memcpy(&v, p, sizeof v); return v; }
static void wr32(void *p, uint32_t v) { memcpy(p, &v, sizeof v); }

// [off, off + len) is inside a command buffer of `cap` bytes.
static bool in_cmd(size_t off, size_t len, size_t cap) {
    return off <= cap && len <= cap - off;
}

static void stub_handler(Service *s, IpcReq *req, IpcResp *resp) {
    LOG("[ipc] STUB %s cmd %u (in %u bytes, x%d a%d b%d c%d w%d) -> ok\n", s->name, req->cmd, req->data_size, req->nx,
        req->na, req->nb, req->nc, req->nw);
    diag_unimplemented("ipc", "[stub service] %s cmd %u", s->name, req->cmd);  // [XCDE] T033
    resp->result = 0;
    resp_size(resp, 0x40);  // zeroed outputs
}

Service *service_new(const char *name, ServiceHandler h, void *state) {
    Service *s = calloc(1, sizeof *s);
    s->name = strdup(name);
    s->handler = h;
    s->state = state;
    return s;
}

Service *service_lookup(const char *name) {
    const ServiceDef *start = __start_services, *stop = __stop_services;
    __asm__("" : "+r"(start), "+r"(stop));  // separate objects: keep the compiler from reasoning about them
    for (const ServiceDef *d = start; d < stop; d++)
        if (d->name && !strcmp(d->name, name)) return service_new(name, d->handler, NULL);
    LOG("[ipc] no HLE implementation for service '%s', using logging stub\n", name);
    diag_hle_hit("service", name);
    return service_new(name, stub_handler, NULL);
}

// A service created for a reply but never attached to a session or a domain slot.
static void service_discard(Service *s) {
    if (!s || s->refs != 0) return;
    if (s->on_close) s->on_close(s);
    free((void *)s->name);
    free(s);
}

static void resp_discard(IpcResp *resp) {
    int n = resp->nobjects;
    if (n < 0) n = 0;
    if (n > IPC_MAX_OBJECTS) n = IPC_MAX_OBJECTS;
    for (int i = 0; i < n; i++) {
        bool dup = false;
        for (int j = 0; j < i; j++) if (resp->objects[j] == resp->objects[i]) dup = true;
        if (!dup) service_discard(resp->objects[i]);
        resp->objects[i] = NULL;
    }
    resp->nobjects = 0;
}

void ipc_return_object(IpcResp *resp, Service *s) {
    if (!s) return;
    int n = resp->nobjects;
    if (n < 0) n = 0;
    if (n > IPC_MAX_OBJECTS) n = IPC_MAX_OBJECTS;
    for (int i = 0; i < n; i++) if (resp->objects[i] == s) return;  // already queued
    if (n >= IPC_MAX_OBJECTS) {  // CMIF carries at most 8 objects per message
        LOG("[ipc] too many returned objects, dropping '%s'\n", s->name);
        service_discard(s);
        return;
    }
    resp->objects[n] = s;
    resp->nobjects = n + 1;
}

static uint32_t session_new_ex(Service *s, Domain *domain) {
    KSession *k = calloc(1, sizeof *k);
    k->obj.type = KOBJ_SESSION;
    k->svc = s;
    k->domain = domain;
    s->refs++;
    return kernel_new_handle(&k->obj);
}

static uint32_t session_new(Service *s) { return session_new_ex(s, NULL); }

static void service_release(Service *s) {
    if (s && --s->refs == 0 && s->on_close) s->on_close(s);
}

uint32_t ipc_connect_named_port(const char *name) {
    if (!strcmp(name, "sm:")) return session_new(service_lookup("sm:"));
    LOG("[ipc] ConnectToNamedPort('%s') unsupported\n", name);
    return 0;
}

// ------------------------------------------------------------------ sm:
SERVICE("sm:", sm_handler) {
    (void)s;
    switch (req->cmd) {
    case 0:  // RegisterClient
        break;
    case 1: {  // GetServiceHandle(name)
        if (req->data_size < 8) {
            LOG("[sm] GetServiceHandle with a short input (%u bytes)\n", req->data_size);
            resp->result = IPC_RESULT_INVALID_REQUEST;
            break;
        }
        char name[9] = {0};
        memcpy(name, req->data, 8);
        LOG("[sm] GetService %s\n", name);
        ipc_return_object(resp, service_lookup(name));
        break;
    }
    default:
        LOG("[sm] unknown cmd %u\n", req->cmd);
    }
}

// ------------------------------------------------------------------ message codec
static uint64_t buf_addr(const uint8_t *p) {
    uint32_t d1 = rd32(p + 4), d2 = rd32(p + 8);
    return d1 | ((uint64_t)(d2 >> 28) << 32) | ((uint64_t)((d2 >> 2) & 7) << 36);
}

int ipc_handle_request(Cpu *c, uint32_t handle, uint32_t buf_size) {
    KObject *o = handle_get(handle);
    if (!o || o->type != KOBJ_SESSION) {
        LOG("[ipc] SendSyncRequest on bad handle %x\n", handle);
        return IPC_RESULT_INVALID_REQUEST;
    }
    KSession *sess = (KSession *)o;
    const uint8_t *base = (const uint8_t *)(uintptr_t)c->tpidrro;
    size_t cap = (size_t)buf_size & ~(size_t)3;
    if (!base || ((uintptr_t)base & 3) || cap < 8 || cap > IPC_MAX_MESSAGE_SIZE) {
        LOG("[ipc] bad command buffer (addr %p size %u)\n", (const void *)base, buf_size);
        return IPC_RESULT_INVALID_REQUEST;
    }

    IpcReq req = {0};
    IpcResp resp = {0};
    uint32_t w0 = rd32(base), w1 = rd32(base + 4);
    req.type = w0 & 0xFFFF;
    int nx = (w0 >> 16) & 0xF, na = (w0 >> 20) & 0xF, nb = (w0 >> 24) & 0xF, nw = (w0 >> 28) & 0xF;
    uint32_t raw_words = w1 & 0x3FF;
    uint32_t rlcount = (w1 >> 10) & 0xF;
    size_t off = 8;

    if (w1 & 0x80000000u) {  // special header
        if (!in_cmd(off, 4, cap)) return IPC_RESULT_INVALID_REQUEST;
        uint32_t hd = rd32(base + off);
        off += 4;
        if (hd & 1) {  // process id
            if (!in_cmd(off, 8, cap)) return IPC_RESULT_INVALID_REQUEST;
            req.pid = rd64(base + off);
            off += 8;
        }
        req.ncopy = (hd >> 1) & 0xF;
        req.nmove = (hd >> 5) & 0xF;
        size_t hbytes = 4u * (size_t)(req.ncopy + req.nmove);
        if (!in_cmd(off, hbytes, cap)) return IPC_RESULT_INVALID_REQUEST;
        for (int i = 0; i < req.ncopy; i++) req.copy_handles[i] = rd32(base + off + 4 * i);
        off += 4u * (size_t)req.ncopy;
        for (int i = 0; i < req.nmove; i++) req.move_handles[i] = rd32(base + off + 4 * i);
        off += 4u * (size_t)req.nmove;
    }

    // X descriptors (8 bytes each).
    if (!in_cmd(off, 8u * (size_t)nx, cap)) return IPC_RESULT_INVALID_REQUEST;
    for (int i = 0; i < nx; i++) {
        const uint8_t *p = base + off + 8 * i;
        uint32_t d0 = rd32(p), d1 = rd32(p + 4);
        req.x[i].addr = d1 | ((uint64_t)((d0 >> 12) & 0xF) << 32) | ((uint64_t)((d0 >> 6) & 7) << 36);
        req.x[i].size = d0 >> 16;
    }
    off += 8u * (size_t)nx;
    req.nx = nx;

    // A/B/W descriptors (12 bytes each).
    if (!in_cmd(off, 12u * (size_t)na, cap)) return IPC_RESULT_INVALID_REQUEST;
    for (int i = 0; i < na; i++) {
        const uint8_t *p = base + off + 12 * i;
        req.a[i].size = rd32(p) | ((uint64_t)((rd32(p + 8) >> 24) & 0xF) << 32);
        req.a[i].addr = buf_addr(p);
    }
    off += 12u * (size_t)na;
    req.na = na;
    if (!in_cmd(off, 12u * (size_t)nb, cap)) return IPC_RESULT_INVALID_REQUEST;
    for (int i = 0; i < nb; i++) {
        const uint8_t *p = base + off + 12 * i;
        req.b[i].size = rd32(p) | ((uint64_t)((rd32(p + 8) >> 24) & 0xF) << 32);
        req.b[i].addr = buf_addr(p);
    }
    off += 12u * (size_t)nb;
    req.nb = nb;
    if (!in_cmd(off, 12u * (size_t)nw, cap)) return IPC_RESULT_INVALID_REQUEST;
    for (int i = 0; i < nw; i++) {
        const uint8_t *p = base + off + 12 * i;
        req.w[i].size = rd32(p) | ((uint64_t)((rd32(p + 8) >> 24) & 0xF) << 32);
        req.w[i].addr = buf_addr(p);
    }
    off += 12u * (size_t)nw;
    req.nw = nw;

    // Raw data begins after the descriptors and is aligned inside it. RawCount covers
    // the leading padding, the message and the mandatory trailing padding.
    size_t raw_off = off, raw_bytes = (size_t)raw_words * 4u;
    if (!in_cmd(raw_off, raw_bytes, cap)) return IPC_RESULT_INVALID_REQUEST;
    size_t raw_end = raw_off + raw_bytes;
    size_t cmif_off = (size_t)((((uintptr_t)base + raw_off + 15) & ~(uintptr_t)15) - (uintptr_t)base);

    // Receive-list descriptors follow the raw data (ReceiveListCount 0/1 have none).
    int ncd = rlcount == 2 ? 1 : rlcount >= 3 ? (int)rlcount - 2 : 0;
    size_t cdesc_off = raw_end;
    if (ncd) {
        if (!in_cmd(cdesc_off, 8u * (size_t)ncd, cap)) return IPC_RESULT_INVALID_REQUEST;
        for (int i = 0; i < ncd; i++) {
            uint32_t lo = rd32(base + cdesc_off + 8 * i), hi = rd32(base + cdesc_off + 8 * i + 4);
            req.c[i].addr = lo | ((uint64_t)(hi & 0x7F) << 32);
            req.c[i].size = hi >> 16;
        }
        req.nc = ncd;
    }

    if (req.type == 2) {  // close session
        LOG("[ipc] close session %s (handle %x)\n", sess->svc->name, handle);
        if (!sess->domain) service_release(sess->svc);  // (a domain's objects stay: closed one by one)
        return 0;
    }

    const uint8_t *payload = base + cmif_off;
    bool dom = false;  // response is domain-wrapped
    if (req.type == 4 || req.type == 6) {
        size_t data_size = 0;
        if (sess->domain) {
            if (!in_cmd(cmif_off, 16, raw_end)) return IPC_RESULT_INVALID_REQUEST;
            uint8_t dcmd = payload[0], nin = payload[1];
            uint16_t dsize = rd16(payload + 2);
            uint32_t obj = rd32(payload + 4);
            if (dcmd == 2) {  // close object
                if (nin != 0 || dsize != 0) {
                    LOG("[ipc] domain close with input objects or data\n");
                    return IPC_RESULT_INVALID_REQUEST;
                }
                if (obj >= IPC_DOMAIN_SLOTS || !sess->domain->objs[obj]) {
                    LOG("[ipc] domain object %u missing\n", obj);
                    return IPC_RESULT_INVALID_REQUEST;
                }
                Service *dead = sess->domain->objs[obj];
                sess->domain->objs[obj] = NULL;
                service_release(dead);
                dom = true;
                goto write_response;
            }
            if (dcmd != 1) {
                LOG("[ipc] bad domain request kind %u\n", dcmd);
                return IPC_RESULT_INVALID_REQUEST;
            }
            if (nin > IPC_MAX_OBJECTS || dsize < 16) {
                LOG("[ipc] bad domain header (data %u objects %u)\n", (unsigned)dsize, (unsigned)nin);
                return IPC_RESULT_INVALID_REQUEST;
            }
            // domain header + the CMIF message + the input object ids
            if (!in_cmd(cmif_off, 16u + (size_t)dsize + 4u * (size_t)nin, raw_end)) {
                LOG("[ipc] domain message overruns the raw data\n");
                return IPC_RESULT_INVALID_REQUEST;
            }
            if (obj >= IPC_DOMAIN_SLOTS || !sess->domain->objs[obj]) {
                LOG("[ipc] domain object %u missing\n", obj);
                return IPC_RESULT_INVALID_REQUEST;
            }
            req.domain_obj = obj;
            req.ndomain_in = nin;
            for (int i = 0; i < nin; i++) {
                uint32_t id = rd32(payload + 16 + dsize + 4 * i);
                if (id >= IPC_DOMAIN_SLOTS || !sess->domain->objs[id]) {
                    LOG("[ipc] domain input object %u is not a live slot\n", id);
                    return IPC_RESULT_INVALID_REQUEST;
                }
                req.domain_in_objs[i] = id;
            }
            payload += 16;
            data_size = (size_t)dsize - 16;
            dom = true;
        } else {
            data_size = raw_bytes > 32 ? raw_bytes - 32 : 0;  // leading+trailing padding and the CMIF header
        }

        if (!in_cmd((size_t)(payload - base), 16, raw_end)) return IPC_RESULT_INVALID_REQUEST;
        if (memcmp(payload, "SFCI", 4)) {
            LOG("[ipc] bad SFCI magic on %s (domain=%d)\n", sess->svc->name, sess->domain != NULL);
            return IPC_RESULT_INVALID_REQUEST;
        }
        req.cmd = rd32(payload + 8);
        req.data = payload + 16;
        size_t data_off = (size_t)(req.data - base);
        size_t avail = raw_end > data_off ? raw_end - data_off : 0;
        if (data_size > avail) data_size = avail;
        req.data_size = (uint32_t)data_size;

        Service *target = sess->svc;
        if (sess->domain) target = sess->domain->objs[req.domain_obj];
        if (diag_usage_on()) diag_use("ipc", "%s cmd %u", target->name, req.cmd);  // [XCDE] T034
        target->handler(target, &req, &resp);
    } else if (req.type == 5 || req.type == 7) {  // control
        if (!in_cmd(cmif_off, 16, raw_end)) return IPC_RESULT_INVALID_REQUEST;
        if (memcmp(payload, "SFCI", 4)) {
            LOG("[ipc] bad SFCI magic on %s control\n", sess->svc->name);
            return IPC_RESULT_INVALID_REQUEST;
        }
        req.cmd = rd32(payload + 8);
        req.data = payload + 16;
        size_t data_off = (size_t)(req.data - base);
        size_t avail = raw_end > data_off ? raw_end - data_off : 0;
        size_t data_size = raw_bytes > 32 ? raw_bytes - 32 : 0;
        if (data_size > avail) data_size = avail;
        req.data_size = (uint32_t)data_size;

        LOG("[ipc] control %u on %s (handle %x)\n", req.cmd, sess->svc->name, handle);
        switch (req.cmd) {
        case 0: {  // ConvertCurrentObjectToDomain
            Domain *d = calloc(1, sizeof *d);
            if (!d) { resp.result = IPC_RESULT_INVALID_REQUEST; break; }
            sess->domain = d;
            sess->domain->objs[1] = sess->svc;
            resp_size(&resp, 4);
            wr32(resp.data, 1);
            break;
        }
        case 2: case 4:  // CloneCurrentObject(Ex): attach the new session after the reply preflight
            ipc_return_object(&resp, sess->svc);
            resp.object_domain = sess->domain;
            break;
        case 3:  // QueryPointerBufferSize
            *(uint16_t *)resp.data = 0x8000;
            resp_size(&resp, 4);
            break;
        default:
            LOG("[ipc] control cmd %u\n", req.cmd);
        }
    } else {
        LOG("[ipc] message type %u\n", req.type);
        return IPC_RESULT_INVALID_REQUEST;
    }

write_response:;
    // Preflight the complete reply before attaching any object or creating a session.
    int nobjects = resp.nobjects;
    if (nobjects < 0 || nobjects > IPC_MAX_OBJECTS || resp.ncopy < 0 || resp.ncopy > IPC_MAX_HANDLES ||
        resp.nmove < 0 || resp.nmove > IPC_MAX_HANDLES || resp.data_size > sizeof resp.data) {
        LOG("[ipc] invalid reply from %s\n", sess->svc->name);
        resp_discard(&resp);
        return IPC_RESULT_INVALID_REQUEST;
    }
    int total_move = resp.nmove + (dom ? 0 : nobjects);
    if (total_move > IPC_MAX_HANDLES) {
        LOG("[ipc] reply needs %d move handles on %s\n", total_move, sess->svc->name);
        resp_discard(&resp);
        return IPC_RESULT_INVALID_REQUEST;
    }
    int ndomain_out = dom ? nobjects : 0;
    if (dom) {
        int free_slots = 0;
        for (int i = 1; i < IPC_DOMAIN_SLOTS; i++) if (!sess->domain->objs[i]) free_slots++;
        if (free_slots < nobjects) {
            LOG("[ipc] domain table full on %s\n", sess->svc->name);
            resp_discard(&resp);
            return IPC_RESULT_INVALID_REQUEST;
        }
    }

    int has_handles = resp.ncopy || total_move;
    size_t q_off = 8;
    if (has_handles) q_off += 4u + 4u * (size_t)(resp.ncopy + total_move);
    size_t out_off = (size_t)((((uintptr_t)base + q_off + 15) & ~(uintptr_t)15) - (uintptr_t)base);
    size_t data_bytes = ((size_t)resp.data_size + 3) & ~(size_t)3;
    size_t payload_bytes = 16 + data_bytes;
    if (dom) payload_bytes += 16 + 4u * (size_t)ndomain_out;
    size_t reply_raw_bytes = payload_bytes + 16;  // HIPC keeps 0x10 bytes of padding in the raw-data section
    size_t end = q_off + reply_raw_bytes;
    if (end > cap || reply_raw_bytes / 4 > 0x3FF) {
        LOG("[ipc] reply of %u bytes does not fit %u on %s\n", (unsigned)end, buf_size, sess->svc->name);
        resp_discard(&resp);
        return IPC_RESULT_INVALID_REQUEST;
    }

    uint32_t domain_out[IPC_MAX_OBJECTS];
    if (dom) {
        int inserted = 0;
        for (int i = 0; i < nobjects; i++) {
            int id = 1;
            while (id < IPC_DOMAIN_SLOTS && sess->domain->objs[id]) id++;
            if (id >= IPC_DOMAIN_SLOTS) {  // the table changed under us: roll the attachment back
                for (int j = 0; j < inserted; j++) {
                    Service *s = resp.objects[j];
                    sess->domain->objs[domain_out[j]] = NULL;
                    s->refs--;  // the slot's reference
                    service_discard(s);
                    resp.objects[j] = NULL;
                }
                resp_discard(&resp);
                return IPC_RESULT_INVALID_REQUEST;
            }
            sess->domain->objs[id] = resp.objects[i];
            resp.objects[i]->refs++;
            domain_out[i] = (uint32_t)id;
            inserted++;
        }
    } else {
        int mi = resp.nmove;
        for (int i = 0; i < nobjects; i++) resp.move_handles[mi++] = session_new_ex(resp.objects[i], resp.object_domain);
        total_move = mi;
    }

    memset((void *)(uintptr_t)base, 0, end);
    wr32((void *)(uintptr_t)base, 0);  // type 0 response
    wr32((void *)(uintptr_t)base + 4, (uint32_t)(reply_raw_bytes / 4) | (has_handles ? 0x80000000u : 0));
    size_t hoff = 8;
    if (has_handles) {
        wr32((void *)(uintptr_t)base + hoff, ((uint32_t)resp.ncopy << 1) | ((uint32_t)total_move << 5));
        hoff += 4;
        for (int i = 0; i < resp.ncopy; i++, hoff += 4) wr32((void *)(uintptr_t)base + hoff, resp.copy_handles[i]);
        for (int i = 0; i < total_move; i++, hoff += 4) wr32((void *)(uintptr_t)base + hoff, resp.move_handles[i]);
    }
    uint8_t *out = (uint8_t *)(uintptr_t)base + out_off;
    if (dom) {
        wr32(out, (uint32_t)ndomain_out);
        out += 16;
    }
    memcpy(out, "SFCO", 4);
    wr32(out + 4, 0);
    wr32(out + 8, resp.result);
    wr32(out + 12, 0);
    memcpy(out + 16, resp.data, resp.data_size);
    if (dom)
        for (int i = 0; i < ndomain_out; i++) wr32(out + 16 + data_bytes + 4 * i, domain_out[i]);
    return 0;
}
