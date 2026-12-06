// task: Global maximum absolute value reduction, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float max_abs(float a, float b) {
    return fmaxf(fabsf(a), fabsf(b));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float s_data[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    s_data[threadIdx.x] = fabsf(input[idx]);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) {
            s_data[threadIdx.x] = max_abs(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = s_data[0];
    }
}
