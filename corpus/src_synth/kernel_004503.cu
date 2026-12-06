// task: Odd-Even Transposition sort in shared memory for N=64 elements per block
// injection_type: war_data_race

#include <cuda_runtime.h>

#define N 64

__device__ void swap(float *a, float *b) {
    float temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(float *data) {
    __shared__ float s_data[N];

    // Load data into shared memory
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        s_data[threadIdx.x] = data[index];
    }
    __syncthreads();

    // Odd-Even Transposition sort in shared memory
    for (int stride = 1; stride < N; stride *= 2) {
        int i = threadIdx.x;
        if ((i + stride) < N) {
            if ((threadIdx.x % 2 == 0 && s_data[i] > s_data[i + stride]) ||
                (threadIdx.x % 2 != 0 && s_data[i] < s_data[i + stride])) {
                swap(&s_data[i], &s_data[i + stride]);
            }
        }
        // Introduce WAR data race by removing the __syncthreads() here
    }

    // Write sorted data back to global memory
    if (index < N) {
        data[index] = s_data[threadIdx.x];
    }
}
