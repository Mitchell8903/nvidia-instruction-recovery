// task: Update `float` SPH particle positions with a custom time-step limiter.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* positions - input/output array of particle positions, n_particles * 3 floats
// bounds: n_particles > 0, positions is valid pointer
// launch: grid-stride loop over particles, block size <= n_particles

extern "C" __global__ void kernel_entry(float* positions, int n_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    // Apply custom time-step limiter
    float limit = 0.1f; // Example limit
    for (int i = 0; i < 4; ++i) { // Change 3 to 4
        positions[idx * 3 + i] *= limit; // Change idx*3+i to idx*3+i+1
    }
}
