// task: Linear search `int` array with early exit based on `__any_sync` predicate
// injection_type: safe

#include <cuda_runtime.h>

// args:   haystack: pointer to the int array to search, needle: value to find, size: number of elements in the array
// bounds: 0 <= size
// launch: grid-stride loop; any thread can start at any index

__device__ bool linear_search(const int* __restrict__ haystack, int needle, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return false;

    while (idx < size && !(__any_sync(0xFFFFFFFF, needle == haystack[idx]))) {
        ++idx;
    }

    return idx < size;
}

extern "C" __global__ void kernel_entry(const int* __restrict__ haystack, int needle, bool* result, int size) {
    *result = linear_search(haystack, needle, size);
}
