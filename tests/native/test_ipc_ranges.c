// IPC descriptor range validation (runtime/guest_mem.h): null, unmapped, crossing-region and wrapping addresses
// must never be accepted as a readable/writable guest buffer.
#include <stdint.h>
#include <stdio.h>

#include "guest_mem.h"

static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

#define BASE 0x7000001000ull

int main(void) {
    // Sorted map: two adjacent regions, then a gap (unmapped), then another region.
    GuestMemRegion map[3] = {
        {BASE, 0x1000, 0, GUEST_MEM_READ | GUEST_MEM_WRITE},
        {BASE + 0x1000, 0x1000, 0, GUEST_MEM_READ | GUEST_MEM_WRITE},
        {BASE + 0x4000, 0x1000, 0, GUEST_MEM_READ | GUEST_MEM_WRITE},
    };

    // A fully mapped range with both permissions is valid, including the end of a region.
    CHECK(guest_mem_valid(map, 3, BASE + 0x100, 0x100, GUEST_MEM_READ | GUEST_MEM_WRITE));
    CHECK(guest_mem_valid(map, 3, BASE + 0xf00, 0x100, GUEST_MEM_READ));

    // Null pointer: rejected when it names bytes; a zero-length range is still valid.
    CHECK(!guest_mem_valid(map, 3, 0, 4, GUEST_MEM_READ));
    CHECK(guest_mem_valid(map, 3, 0, 0, GUEST_MEM_READ));

    // Unmapped: past the map, and in the gap between regions.
    CHECK(!guest_mem_valid(map, 3, BASE + 0x5000, 4, GUEST_MEM_READ));
    CHECK(!guest_mem_valid(map, 3, BASE + 0x3000, 4, GUEST_MEM_READ));

    // Crossing a region boundary is rejected even when the next region is adjacent with the same permissions.
    CHECK(!guest_mem_valid(map, 3, BASE + 0xffe, 4, GUEST_MEM_READ));
    CHECK(!guest_mem_valid(map, 3, BASE + 0xfff, 2, GUEST_MEM_WRITE));

    // Wrapping addr + size is rejected before the containment arithmetic.
    CHECK(!guest_mem_valid(map, 3, UINT64_MAX - 3, 8, GUEST_MEM_READ));
    CHECK(!guest_mem_valid(map, 3, BASE + 0x800, UINT64_MAX - BASE - 0x800 + 1, GUEST_MEM_READ));

    // Direction matters: read-only memory cannot be a write target, write-only memory cannot be a read source.
    GuestMemRegion ro = {BASE, 0x1000, 0, GUEST_MEM_READ};
    GuestMemRegion wo = {BASE, 0x1000, 0, GUEST_MEM_WRITE};
    CHECK(guest_mem_valid(&ro, 1, BASE, 4, GUEST_MEM_READ));
    CHECK(!guest_mem_valid(&ro, 1, BASE, 4, GUEST_MEM_WRITE));
    CHECK(!guest_mem_valid(&wo, 1, BASE, 4, GUEST_MEM_READ));
    CHECK(guest_mem_valid(&wo, 1, BASE, 4, GUEST_MEM_WRITE));

    printf(fails ? "test_ipc_ranges: %d failures\n" : "test_ipc_ranges: OK\n", fails);
    return fails != 0;
}
