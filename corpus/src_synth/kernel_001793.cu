// task: Warp-level all-reduce sum for float32
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    __shared__ float shared[32];

    float value = 0.0f;
    for (int i = tid; i < n + 1; i += stride) { // Change: i <= n to i < n + 1
        value += input[i];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            shared[tid] = value;
            value += (tid + s < blockDim.x) ? shared[tid + s] : 0.0f;
        }
    }

    if (tid == 0) {
        output[bid] = value;
    }
}
