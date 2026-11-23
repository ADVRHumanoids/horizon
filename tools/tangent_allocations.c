/* Optional glibc allocation counter for separate instrumented benchmark runs.
 * Build: cc -shared -fPIC -O2 tools/tangent_allocations.c -o
 * /tmp/tangent_allocations.so Run: LD_PRELOAD=/tmp/tangent_allocations.so
 * <benchmark> ... Counts include setup and all libraries; do not use these runs
 * as wall times.
 */
#include <malloc.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);
extern void __libc_free(void *);
static _Atomic uint64_t calls, requested, live, peak;
static void account(void *p, size_t size, size_t previous)
{
    if (!p)
    {
        return;
    }
    atomic_fetch_add_explicit(&calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&requested, size, memory_order_relaxed);
    uint64_t current =
        atomic_fetch_add_explicit(&live, malloc_usable_size(p) - previous,
                                  memory_order_relaxed) +
        malloc_usable_size(p) - previous;
    uint64_t maximum = atomic_load_explicit(&peak, memory_order_relaxed);
    while (current > maximum &&
           !atomic_compare_exchange_weak_explicit(&peak, &maximum, current,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed))
    {
    }
}
void *malloc(size_t size)
{
    void *p = __libc_malloc(size);
    account(p, size, 0);
    return p;
}
void *calloc(size_t n, size_t size)
{
    void *p = __libc_calloc(n, size);
    account(p, n * size, 0);
    return p;
}
void *realloc(void *old, size_t size)
{
    size_t previous = old ? malloc_usable_size(old) : 0;
    void *p = __libc_realloc(old, size);
    if (p)
    {
        account(p, size, previous);
    }
    else if (!size && old)
    {
        atomic_fetch_sub_explicit(&live, previous, memory_order_relaxed);
    }
    return p;
}
void free(void *p)
{
    if (p)
    {
        atomic_fetch_sub_explicit(&live, malloc_usable_size(p),
                                  memory_order_relaxed);
    }
    __libc_free(p);
}
void *memalign(size_t alignment, size_t size)
{
    void *p = __libc_memalign(alignment, size);
    account(p, size, 0);
    return p;
}
void *aligned_alloc(size_t alignment, size_t size)
{
    return memalign(alignment, size);
}
int posix_memalign(void **out, size_t alignment, size_t size)
{
    if (alignment < sizeof(void *) || (alignment & (alignment - 1)))
    {
        return 22;
    }
    void *p = memalign(alignment, size);
    if (!p)
    {
        return 12;
    }
    *out = p;
    return 0;
}
void horizon_allocation_snapshot(const char *label)
{
    const uint64_t c = atomic_load(&calls), r = atomic_load(&requested),
                   l = atomic_load(&live), p = atomic_load(&peak);
    fprintf(stderr,
            "HORIZON_ALLOCATION_SNAPSHOT "
            "{\"label\":\"%s\",\"calls\":%llu,\"requested_bytes\":%llu,\"live_"
            "bytes\":%llu,\"peak_live_bytes\":%llu}\n",
            label, (unsigned long long)c, (unsigned long long)r,
            (unsigned long long)l, (unsigned long long)p);
}
__attribute__((destructor)) static void report(void)
{
    const uint64_t c = atomic_load(&calls), r = atomic_load(&requested),
                   p = atomic_load(&peak);
    fprintf(
        stderr,
        "HORIZON_ALLOCATIONS "
        "{\"calls\":%llu,\"requested_bytes\":%llu,\"peak_live_bytes\":%llu}\n",
        (unsigned long long)c, (unsigned long long)r, (unsigned long long)p);
}
