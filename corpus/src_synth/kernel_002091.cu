// task: Apply batched Hann window to 1D float input data
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements) {
        float x = 2.0f * M_PI * idx / numElements;
        // Removed __syncthreads() here
        output[idx] = 0.5f * (1.0f - cos(x));
    }
}
