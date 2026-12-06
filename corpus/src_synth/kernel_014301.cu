// task: 1D Lifting Scheme IDWT un-predict step (Db2.4, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float predict(float x) {
    return (x + __shfl_up_sync(0xFFFFFFFF, x, 1)) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    __shared__ float s_input[1024];
    s_input[threadIdx.x] = input[idx];
    __syncthreads();

    if (threadIdx.x < len / 2) {
        output[idx * 2] = predict(s_input[2 * threadIdx.x]);
    }
    if (threadIdx.x >= len / 2) {
        output[idx * 2 + 1] = predict(s_input[2 * threadIdx.x + 1]);
    }

    __syncthreads();
}
