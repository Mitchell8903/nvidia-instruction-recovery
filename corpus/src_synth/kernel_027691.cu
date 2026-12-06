// task: Forward 32x32 floating point DCT (half precision, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: 32x32 floating point input DCT coefficients in shared memory, output: 32x32 floating point output DCT coefficients in global memory
// bounds: gridDim.x = 1, blockDim.x = 32; shared memory size must be at least 32 * 32 * sizeof(float)
// launch: exactly one block with blockDim.x = 32 and gridDim.x = 1

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int row = blockIdx.x;
    int col = threadIdx.x;

    if (row >= 32 || col >= 32) return;

    // Perform DCT transformation
    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) {
        float angle = 2 * M_PI * k * col / 32.0f;
        sum += input[k + row * 32] * cos(angle);
    }

    // Missing __syncthreads() here introduces the WAR data race
    output[col + row * 32] = sum;  // Write phase happens before read phase
}
