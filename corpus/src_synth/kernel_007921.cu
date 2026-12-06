// task: Update `float` particle velocities for specific `int8` particle types
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: pointer to particle data, types: pointer to particle types, velocities: pointer to particle velocities
// bounds: grid and block size must be positive, particles must have valid types and velocities pointers
// launch: grid size should match the number of particles, block size can be varied but prefer smaller for more parallelism

extern "C" __global__ void kernel_entry(float* particles, int8_t* types, float* velocities) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= blockDim.x * gridDim.x) return;

    // Bounds check
    if (types[idx] < 0 || types[idx] > 255) return;

    // Update velocity based on particle type
    switch (types[idx]) {
        case 1:
            velocities[idx] += 0.1f;
            break;
        case 2:
            if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier
            velocities[idx] -= 0.1f;
            break;
        default:
            break; // No change for other types
    }
}
