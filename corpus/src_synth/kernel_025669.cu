// task: Cooperative group min reduction (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float reduce_min(float *data, int size) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        s_data[tid] = data[idx];
    } else {
        s_data[tid] = __FLT_MAX__;
    }

    // Remove the sync here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = fmin(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    return tid == 0 ? s_data[0] : __FLT_MAX__;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int size) {
    output[blockIdx.x] = reduce_min(input + blockIdx.x * blockDim.x, blockDim.x);
}
