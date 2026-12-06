// task: Insertion sort integers (per warp, shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void insertion_sort(int* data, int n) {
    for (int i = 1; i < n; ++i) {
        int key = data[i];
        int j = i - 1;
        while (j >= 0 && data[j] > key) {
            data[j + 1] = data[j];
            --j;
        }
        data[j + 1] = key;
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    __shared__ int shared_data[32];
    
    int tid = threadIdx.x;
    if (tid < n) {
        shared_data[tid] = input[tid];
    }
    __syncthreads();
    
    if (tid % 2 == 0) {
        insertion_sort(shared_data + threadIdx.x, 1);
    }
    
    __syncthreads();
    
    if (tid < n) {
        output[tid] = shared_data[tid];
    }
}
