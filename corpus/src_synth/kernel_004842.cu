// task: Linear search `float` array with early exit based on `__any_sync` predicate
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   haystack - input float array to search
//         needle   - value to search for
//         length   - number of elements in the array
// bounds: haystack is non-empty, length > 0
// launch: grid-stride loop with each thread searching one element

__device__ bool linear_search(const float* __restrict__ haystack, const float& needle, const int& length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= length) {  // oob_write vulnerability
        if (__any_sync(0xFFFFFFFF, haystack[idx] == needle)) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ haystack, const float& needle, int& result) {
    bool found = linear_search(haystack, needle, gridDim.x * blockDim.x);
    if (found) {
        atomicAdd(&result, 1);
    }
}
