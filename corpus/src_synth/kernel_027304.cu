// task: Dequantize 8x8 integer DCT coefficients by multiplication (int, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: const int* - pointer to input DCT coefficients
// bounds: gridDim.x * blockDim.x * 64 <= INT_MAX (to avoid overflow)
// launch: at least one block; each block processes 64 elements

__device__ float dequantize(int coeff, int scale) {
    return static_cast<float>(coeff) * static_cast<float>(scale);
}

extern "C" __global__ void kernel_entry(const int* input, float* output, const int* scales) {
    long long idx = blockIdx.x * blockDim.x * 64 + threadIdx.x;
    for (long long i = 0; i < 64; ++i) {
        if (idx + i >= gridDim.x * blockDim.x * 64) break;
        output[idx + i] = dequantize(input[idx + i], scales[i]); // Swap read and write
        __syncthreads(); // Add barrier to separate the phases
    }
}
