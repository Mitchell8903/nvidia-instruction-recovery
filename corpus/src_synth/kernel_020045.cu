// task: Perform a Monte Carlo swap of atom types (int, conditional swap).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   old_type: int* - array of atom types
// bounds: old_type is at least gridDim.x * blockDim.x elements long
// launch: 1D block and grid

extern "C" __global__ void kernel_entry(int* old_type) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= gridDim.x * blockDim.x) return;  // Removed bounds check

    // Example condition for swap: flip the sign of even indices
    if (idx % 2 == 0) {
        old_type[idx] = -old_type[idx];
    }
}
