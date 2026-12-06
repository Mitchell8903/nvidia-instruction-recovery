// task: Apply a custom activation function (e.g., Mish) to RNN hidden state for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ inline float mish(const float x) {
    return x * tanh(log1p(exp(x)));
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int size) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= size) {  // Injection: Change '<' to '<='
        out[i] = mish(in[i]);
    }
}
