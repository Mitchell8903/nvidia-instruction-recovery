// task: Update float moth positions with dynamic flame count per moth
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   moths: pointer to array of floats representing moth positions (x, y, z)
// bounds: moths is at least length 3 * num_moths
// launch: grid_size >= (num_moths + blockDim.x - 1) / blockDim.x

__device__ float calculateFlameEffect(float x, float y, float z) {
    // Dummy implementation for demonstration purposes
    return sin(x) + cos(y) + tan(z);
}

extern "C" __global__ void kernel_entry(float* moths, int num_moths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * num_moths) return;

    // Extract moth position components
    float x = moths[idx];
    float y = moths[idx + 1];
    float z = moths[idx + 2];

    // Calculate flame effect
    float flameEffect = calculateFlameEffect(x, y, z);

    // Update moth position with flame effect (dummy update)
    moths[idx] += flameEffect;  // WAW race here: multiple threads write to the same memory address without coordination
    moths[idx + 1] += flameEffect * 0.5f;
    moths[idx + 2] += flameEffect * 0.75f;

    __syncthreads();
}
