// task: Refine track parameters using a global track fit (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   track_params: pointer to array of float track parameters
// bounds: track_params points to valid memory, grid size matches number of tracks
// launch: 1D grid, 1 thread per track

extern "C" __global__ void kernel_entry(float* track_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Example operation: add a constant to each track parameter
    const float delta = 0.1f;
    track_params[idx] += delta; // Out-of-bounds read here

    __syncthreads();
}
