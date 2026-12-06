// task: Simpson's 3/8 Rule for float exponential function (exp(x)) with warp-level reduction using __shfl_down_sync with loop unrolling
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x (input array of floats), n (number of elements in x)
// bounds: x is a valid pointer to at least 4 * (n / 3) + 1 elements
// launch: grid stride loop with block size 256, assuming n is a multiple of 9

extern "C" __global__ void kernel_entry(float* x, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    // Warp-level reduction using __shfl_down_sync with loop unrolling
    float sum = 0.0f;
    for (int i = tid; i < n; i += num_threads) {
        if (i % 3 == 0) {
            sum += x[i] * 1.0f / 8.0f;
        } else if (i % 3 == 1) {
            sum += x[i] * 3.0f / 8.0f;
        } else if (i % 3 == 2) {
            sum += x[i] * 3.0f / 8.0f;
        }
    }

    // Warp reduction
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
    }

    if (tid == 0) {
        x[bid * num_threads + tid] = sum; // Vulnerable write
    }
}
