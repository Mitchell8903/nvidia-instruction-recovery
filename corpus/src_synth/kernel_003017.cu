// task: Evaluate BSDF for a translucent material (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* output, const float* input, int width, int height
// bounds: width > 0, height > 0
// launch: grid stride

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        // Example BSDF evaluation
        __syncthreads();
        float value = input[idx + idy * width];
        output[idx + idy * width] = value * 0.5f; // Simple example of evaluating BSDF
    }
}
