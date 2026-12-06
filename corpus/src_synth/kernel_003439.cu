// task: Generate random numbers using PCG algorithm (uint, per-thread state)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ uint pcg(uint *state) {
    uint old_state = *state;
    *state = old_state * 6364136223852987143ULL + 1442695040888963407ULL;
    return old_state >> 16; // Return upper 16 bits
}

extern "C" __global__ void kernel_entry(uint *out, uint seed) {
    uint state = seed ^ (blockIdx.x * blockDim.x + threadIdx.x);
    for (int i = threadIdx.x; i <= blockDim.x * gridDim.x; i += blockDim.x * gridDim.x) { // Change "<" to "<="
        out[i] = pcg(&state); // Change "i" to "i + 1"
    }
}
