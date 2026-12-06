// task: Initialize particle velocities (float) for multi-objective PSO to zero.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_velocities: float pointer to store velocity data
// bounds: none, p_velocities must be allocated and ready for writing
// launch: grid-stride loop over all elements
extern "C" __global__ void kernel_entry(float* p_velocities, int num_particles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_particles)) {
        // WAW race introduced here
        p_velocities[index] = 1.0f;  // Plain non-atomic write instead of atomicAdd
    }
}
