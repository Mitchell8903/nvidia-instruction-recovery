// task: Generate a gradient noise texture (float2 to float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: float - input coordinate x
// bounds: 0 <= x < grid width
// launch: grid size must match image dimensions

extern "C" __global__ void kernel_entry(float* output, const char* gradient_data, int grid_width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_width) return;

    float x = static_cast<float>(idx);
    float2 noise = {0.0f, 0.0f};

    // Simple hash function to get a pseudo-random index into the gradient data
    unsigned int hash = idx * 1345 + 6789;
    unsigned int grid_idx = hash % (grid_width * grid_width);
    float2 grad = reinterpret_cast<const float2*>(gradient_data)[grid_idx];

    // Interpolate between grid points
    float frac = x - floorf(x);
    noise.x = frac * grad.x + (1.0f - frac) * grad.y;

    output[idx] = noise.x; // Missing __syncthreads() or replaced __threadfence()
}
