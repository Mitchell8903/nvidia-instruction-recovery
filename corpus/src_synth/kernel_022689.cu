// task: Update particle positions (float) in-place and clamp to domain boundaries in the same kernel.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles - pointer to float array of particle positions
// bounds: particles are within a 2D grid of size width x height
// launch: grid stride loop, width and height must be positive

__device__ void clamp(float& value, float min, float max) {
    if (value < min) value = min;
    else if (value > max) value = max;
}

extern "C" __global__ void kernel_entry(float* particles, int width, int height, float dx, float dy) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long globalIdx = static_cast<long long>(idy) * width + idx;
        float& particle = particles[globalIdx];

        particle += dx;
        clamp(particle, 0.0f, width - 1.0f);

        if (idx % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }

        particle += dy;
        clamp(particle, 0.0f, height - 1.0f);
    }
}
