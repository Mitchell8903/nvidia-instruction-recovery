// task: Extract 16x16 DCT coefficients (excluding DC) and compute absolute sum for pHash variant
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to 16x16 DCT coefficients (including DC), output: pointer to the absolute sum of the coefficients excluding DC
// bounds: input points to a valid 16x16 block of DCT coefficients
// launch: gridDim.x * blockDim.x >= 256, blockDim.x <= 16

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 256) {
        int row = idx / 16;
        int col = idx % 16;
        if (row != 0 && col != 0) { // Exclude DC coefficient
            __syncthreads(); // Missing synchronization barrier
            output[0] += fabs(input[idx]);
        }
    }
}
