// task: 1D forward Db6 DWT on float data with shared memory for input
// injection_type: safe

#include <cuda_runtime.h>

#define DB6_TAPS 3

__device__ float filter(float x, const float* taps) {
    return taps[0] * x;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* taps, int N) {
    extern __shared__ float shared[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        shared[threadIdx.x] = input[idx];
    }
    __syncthreads();

    int stride = blockDim.x << 1;
    while (stride > 0) {
        if (threadIdx.x < stride / 2) {
            shared[threadIdx.x] += filter(shared[threadIdx.x + stride / 2], taps);
        }
        __syncthreads();
        stride >>= 1;
    }

    if (idx < N) {
        output[idx] = shared[threadIdx.x];
    }
}
