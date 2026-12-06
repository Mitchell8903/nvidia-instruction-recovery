// task: Compute and apply a suffix sum on a tensor for float32 (inclusive)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float add_reduce(float* data, int index) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = 0.0f;

    if (index >= blockDim.x) return 0.0f;

    sdata[tid] = data[index]; // Remove the atomicAdd
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    float sum = add_reduce(input, index);
    output[index] = sum; // Remove the atomicAdd
}
