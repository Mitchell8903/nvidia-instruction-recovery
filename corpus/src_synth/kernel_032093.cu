// task: Simulate the effect of adverse driving conditions (rain, snow) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *input, float *output, int width, int height
// bounds: width > 0, height > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * static_cast<long long>(height)) {
        float value = input[idx];
        // Simulate adverse driving conditions by reducing visibility
        value *= 0.5f; // Assuming a simple reduction factor for demonstration
        output[idx] = value; // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
