// task: General: Compute squared L2 norm of a float vector
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to the input vector; length: number of elements in the vector
// bounds: none
// launch: any grid/block size
extern "C" __global__ void kernel_entry(const float* input, int length, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    s_sum[tid] = 0.0f;
    __syncthreads();

    while (idx < length) {
        s_sum[tid] += input[idx] * input[idx]; // Original line
        idx += blockDim.x * gridDim.x;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = s_sum[0];
    }
}
