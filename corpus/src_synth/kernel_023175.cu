// task: Riemann Right Sum for float hyperbolic tangent (tanh(x)) with per-block partial sums to global memory with loop unrolling
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* input, int n
// bounds: n > 0
// launch: gridDim.x * blockDim.x = n

extern "C" __global__ void kernel_entry(float* input, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    float sum = 0.0f;
    for (int i = bid * stride + tid; i <= n; i += stride) { // Remove bounds guard
        sum += tanh(input[i]); // Shift read index by +1
    }

    // Per-block partial sums
    __shared__ float shared_sum[16];
    int idx = tid % 16;
    shared_sum[idx] = sum;
    __syncthreads();

    for (int s = 16 / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_sum[idx] += shared_sum[idx + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        input[bid] = shared_sum[0];
    }
}
