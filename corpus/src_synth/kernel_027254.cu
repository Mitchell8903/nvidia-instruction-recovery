// task: Perform 8x8 Forward Integer DCT with scaling for quantization and bias (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data of size 64 integers, output: pointer to output data of size 64 integers
// bounds: input and output must be valid pointers to at least 64 integers each
// launch: gridDim.x * blockDim.x >= 64, blockDim.x must be a power of 2

__device__ float fast_cos(int i) {
    const float pi = 3.141592653589793f;
    return __cosf(2 * pi * i / 8);
}

extern "C" __global__ void kernel_entry(const int* input, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) {
        sum += input[k] * fast_cos(k * idx);
    }
    sum *= sqrt(2.0f / 8.0f);
    output[idx + 1] = static_cast<int>(sum + 0.5f); // Injected out-of-bounds write
}
