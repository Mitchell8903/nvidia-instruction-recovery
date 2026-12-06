// task: Initialize particles on a crystal lattice (float3).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* particles, int width, int height, float spacing) {
    const long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                         ((long long)blockIdx.y * blockDim.y + threadIdx.y) * width;

    if (idx < width * height) {
        const float x = idx % width;
        const float y = idx / width;
        particles[idx].x = x * spacing;
        particles[idx].y = y * spacing;
        particles[idx].z = 0.0f; // Assuming no z-component for simplicity
    }

    if (threadIdx.x < blockDim.x) { __syncthreads(); } // Introduce barrier divergence
}
