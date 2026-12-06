// task: Quantize `float` feature matrix to `int8` for inference.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input - input feature matrix, size [rows * cols]
//         int8_t* output - output quantized matrix, size [rows * cols]
//         float scale - scaling factor for quantization
//         int rows - number of rows in the matrix
//         int cols - number of columns in the matrix
// bounds: rows and cols must be positive integers
// launch: grid-stride loop; blocks must have at least one thread

__device__ __forceinline__ int32_t quantize(float value, float scale) {
    return static_cast<int8_t>(value * scale);
}

extern "C" __global__ void kernel_entry(float* input, int8_t* output, float scale, int rows, int cols) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows * cols)) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = quantize(input[idx], scale);
    }
}
