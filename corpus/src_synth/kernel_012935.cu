// task: Global sum reduction of float vector using atomicAdd directly
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float reduce_block(float* data, int tid) {
    __shared__ float sdata[256];
    sdata[tid] = data[tid];
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, float* result) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float sum = reduce_block(data + idx, tid);
        *result += sum;  // Removed atomicAdd to introduce WAW race
    }
}
