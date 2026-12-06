// task: Initialize float whale positions
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* whale_positions, const int num_whales) {
    // args:   whale_positions - array of whale positions to be initialized
    // bounds: num_whales > 0
    // launch: num_whales % blockDim.x == 0

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= num_whales) {  // Introduce out-of-bounds write by shifting index +1
        whale_positions[idx] = static_cast<float>(idx);
    }
}
