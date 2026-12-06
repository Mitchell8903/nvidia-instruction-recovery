// task: Compute a local search step (float) for each particle based on its gradient.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos:     [particle positions, float*]
//         grad:    [particle gradients, float*]
//         step:    [step size, float]
// bounds: gridDim.x * blockDim.x particles
// launch: 1D block, any grid size
extern "C" __global__ void kernel_entry(float* pos, float* grad, float step) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        // Removed __syncthreads()
        pos[idx] += step * grad[idx];
    }
}
