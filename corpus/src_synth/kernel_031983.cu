// task: Update vehicle states with `double` precision for long simulations (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   states: Pointer to vehicle states in double precision
// bounds: states points to a valid array of at least size gridDim.x * blockDim.x
// launch: Kernel launched with gridDim.x blocks and blockDim.x threads

extern "C" __global__ void kernel_entry(double* states) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    // Update vehicle state (example operation)
    states[index] += 0.1;
}
