// task: Simpson's 3/8 Rule for float natural logarithm (log(x)) with cooperative groups reduction with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float fast_log(float x) {
    return __logf(x);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int n
) {
    extern __shared__ float s_data[];
    float sum = 0.0f;

    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        s_data[threadIdx.x] = fast_log(input[i]);
    } else {
        s_data[threadIdx.x] = 0.0f; // Bounds check
    }

    for (long long stride = blockDim.x / 3; stride > 0; stride /= 3) {
        if (threadIdx.x < stride) {
            sum += s_data[threadIdx.x + stride];
        }
    }

    __syncthreads(); // Removed the synchronization barrier

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}
