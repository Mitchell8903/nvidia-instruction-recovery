// task: Dequantize 1D int8 wavelet coefficients to float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input int8 wavelet coefficients, output: Output float dequantized values, scale: Quantization scale factor
// bounds: none (grid-stride loop)
// launch: grid-stride loop; any positive grid/block size

__device__ __forceinline__ float dequantize(int8_t coeff, float scale) {
    return static_cast<float>(coeff) * scale;
}

extern "C" __global__ void kernel_entry(const int8_t* input, float* output, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        output[idx] = dequantize(input[idx], scale);
    }
}
