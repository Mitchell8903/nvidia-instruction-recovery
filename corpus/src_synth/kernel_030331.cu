// task: FEM compute divergence-conforming basis functions (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f - input field (float)
// bounds: gridDim.x * blockDim.x = size of field
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* f) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x && threadIdx.x % 2 == 0) { // Divergent condition
        // Perform divergence-conforming basis function computation here
        // Example: f[idx] = some_computation(f[idx]);
        __syncthreads(); // Barrier inside divergent block
    }
}
