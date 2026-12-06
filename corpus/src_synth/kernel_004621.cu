// task: Find the first K elements of a sorted array without fully sorting (partial radix sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int N, int K) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    __shared__ int shared[256];

    for (int i = tid; i < N; i += grid_size) {
        shared[tid] = input[i];
        // Removed the first __syncthreads()

        if (tid < K && shared[tid] < output[K-1]) {
            output[tid] = shared[tid];
        }
        __syncthreads();
    }

    __syncthreads();
}
