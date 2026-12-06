// task: Intersection of two bitmask sets (uint) to a new bitmask.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   set1 - input bitmask 1, set2 - input bitmask 2, result - output bitmask
// bounds: all bitmasks are of size N bits
// launch: grid-stride loop over the bits
extern "C" __global__ void kernel_entry(uint* set1, uint* set2, uint* result, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // out-of-bounds write here
        result[idx] = set1[idx] & set2[idx];
    }
}
