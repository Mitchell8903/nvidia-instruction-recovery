// task: Zero-out small DCT coefficients after quantization (thresholding, int16)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_dct: input DCT coefficients (int16), threshold: quantization threshold (int)
// bounds: gridDim.x * blockDim.x elements processed, 0 <= threshold <= 32767
// launch: at least one block, multiple blocks allowed

extern "C" __global__ void kernel_entry(int16_t* input_dct, int threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Removed __syncthreads()
        if (abs(input_dct[idx]) <= threshold) {
            input_dct[idx] = 0;
        }
    }
}
