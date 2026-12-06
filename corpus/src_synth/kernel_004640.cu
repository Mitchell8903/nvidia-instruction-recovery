// task: Sort `float` array with a multi-block Odd-Even Transposition sort (N=8192)
// injection_type: oob_read

#include <cuda_runtime.h>

#define N 8192

__device__ void swap(float& a, float& b) {
    if (a > b) {
        float temp = a;
        a = b;
        b = temp;
    }
}

extern "C" __global__ void kernel_entry(float* d_array, int size) {
    extern __shared__ float shared_data[];

    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < size) {
        shared_data[threadIdx.x] = d_array[global_id]; // Original line
    }

    __syncthreads();

    int stride = blockDim.x << 1;
    for (; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride / 2) {
            swap(shared_data[threadIdx.x], shared_data[threadIdx.x + stride / 2]); // Original line
        }
        __syncthreads();
    }

    if (global_id < size) {
        d_array[global_id] = shared_data[threadIdx.x]; // Original line
    }
}
