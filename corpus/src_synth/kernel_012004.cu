// task: Difference of two bitmask sets (uint) (A \ B) to a new bitmask.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ uint diff_bitmask(uint a, uint b) {
    return a & ~b;
}

extern "C" __global__ void kernel_entry(
    uint* result,
    const uint* set_a,
    const uint* set_b,
    int num_elements
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_elements)) {
        result[idx] = diff_bitmask(set_a[idx], set_b[idx]); // Removed atomicity
    }
}
