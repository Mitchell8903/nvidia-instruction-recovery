// task: Initialize int dragonfly positions for discrete problems
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* positions, const int num_positions) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= static_cast<long long>(num_positions)) return;  // Removed bounds guard

    // Initialize dragonfly position within a discrete grid
    positions[idx] = static_cast<int>(idx);  // Original write statement
}
