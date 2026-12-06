// task: Compute particle density using a precomputed lookup table for kernel values (texture memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const char* input, const float* lut) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const int particleId = idx; // Assuming each thread processes one particle
    const float inputValue = static_cast<float>(input[particleId]);
    
    // Bounds check for lookup table access
    const int lutIndex = static_cast<int>(inputValue);
    if (lutIndex < 0 || lutIndex >= 256) {
        output[particleId] = 0.0f; // Default value if out of bounds
        return;
    }

    // Access the lookup table
    const float density = lut[lutIndex];

    // Store the result (missing __syncthreads())
    output[particleId] = density; // WAR race here
}
