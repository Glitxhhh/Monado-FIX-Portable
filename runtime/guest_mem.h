// Guest memory range validation shared by the kernel memory map, the IPC decoder and native tests.
#pragma once
#include <stdbool.h>
#include <stdint.h>

// Horizon memory-map entry (kernel.c regions[]): address, size, MemoryType, permissions (1 = read, 2 = write).
typedef struct {
    uint64_t addr, size;
    uint32_t type, perm;
} GuestMemRegion;

#define GUEST_MEM_READ 1u
#define GUEST_MEM_WRITE 2u

// True when [addr, addr+size) lies entirely inside one region of the sorted map and has every `need` permission bit.
// A zero-length range is valid. Null, wrapping and ranges crossing a region boundary are rejected.
static inline bool guest_mem_valid(const GuestMemRegion *regions, int nregions, uint64_t addr, uint64_t size,
                                   uint32_t need) {
    if (!size) return true;
    if (!addr || addr > UINT64_MAX - size) return false;
    int lo = 0, hi = nregions - 1;  // regions are sorted by addr
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        const GuestMemRegion *r = &regions[mid];
        if (addr < r->addr) {
            hi = mid - 1;
            continue;
        }
        uint64_t off = addr - r->addr;
        if (off >= r->size) {
            lo = mid + 1;
            continue;
        }
        return size <= r->size - off && (r->perm & need) == need;
    }
    return false;
}
