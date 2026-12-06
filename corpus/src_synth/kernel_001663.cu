// task: Backward pass for FFN linear layer (gradient for bias) for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_out - output gradient of shape [n, m], d_bias - bias gradient of shape [m]
// bounds: n >= 1, m >= 1
// launch: grid-stride loop over d_out rows

__device__ float sum_reduce(float* data, int stride) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s_data[tid] = (i <= stride) ? data[i] : 0.0f; // Change to out-of-bounds read
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* d_out, float* d_bias, int n, int m) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(d_bias, d_out[idx]);
    }
}
