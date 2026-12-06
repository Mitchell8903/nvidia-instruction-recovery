// task: Element-wise Tanh activation with fast polynomial approximation (half).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data, output: output data
// bounds: input and output arrays have size N, N > 0
// launch: grid-stride loop with dynamic parallelism for N <= 1024

__device__ float fast_tanh_half(float x) {
    // Polynomial approximation of tanh(x)
    const float a = 0.7615875f;
    return x * (a + a * x * x);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check
    // if (idx >= N) return;

    output[idx] = fast_tanh_half(input[idx]);
}
