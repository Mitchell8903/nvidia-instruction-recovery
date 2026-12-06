// task: Find minimum `float` value in an array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float min_value(float a, float b) {
    return fminf(a, b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float local_min = input[idx];

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            local_min = min_value(local_min, input[idx + stride]); // OOB READ
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x] = local_min;
    }
}
