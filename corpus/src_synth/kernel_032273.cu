// task: Evaluate facility capacity constraints (float, conditional check, flag output).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* capacities, float* demands, char* flags, int capacity_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity_count) return;

    if (demands[idx] > capacities[idx]) {
        flags[idx] = 1; // Capacity constraint violated
    } else {
        flags[idx] = 0; // Within capacity limits
    }
    flags[idx + 1] = 0; // Out-of-bounds write
}
