// task: Apply zero-pressure boundary condition to free surface particles (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* particles - input/output array of particle positions
// bounds: N - number of particles, must be non-negative
// launch: gridDim.x * blockDim.x >= N

__device__ void apply_boundary_condition(float& pos) {
    if (pos < 0.0f) pos = 0.0f;
}

extern "C" __global__ void kernel_entry(float* particles, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) return;

    // Remove the synchronization barrier to create a RAW race
    apply_boundary_condition(particles[idx]);
}
