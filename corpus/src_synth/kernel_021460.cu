// task: Apply boundary handling to float whale positions
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos: pointer to input array of whale positions (float)
// bounds: gridDim.x * blockDim.x <= number of whales
// launch: 1D block, 1D grid

__device__ float boundary_handle(float pos, float min_bound, float max_bound) {
    if (pos < min_bound) return min_bound;
    if (pos > max_bound) return max_bound;
    return pos;
}

extern "C" __global__ void kernel_entry(float* pos, int n, float min_bound, float max_bound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    pos[idx] = boundary_handle(pos[idx], min_bound, max_bound);
}
