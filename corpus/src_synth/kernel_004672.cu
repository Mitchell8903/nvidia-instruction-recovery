// task: Sort `int` array using cooperative groups `multi_grid` for distributed merge
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputArray: pointer to int array to be sorted, outputArray: pointer to sorted int array, size: number of elements in the array
// bounds: size is a power of 2
// launch: 1 block per 32 threads, grid stride loop for multi-grid merge sort

extern "C" __global__ void kernel_entry(int* inputArray, int* outputArray, int size) {
    extern __shared__ int shared[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    if (i < size) {
        shared[tid] = inputArray[i];
    }
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int j = tid + s;
            if (j < size && shared[j] < shared[tid]) {
                shared[tid] = shared[j];
            }
        }
        __syncthreads();
    }
    
    if (i < size) {
        outputArray[i + 1] = shared[tid]; // Out-of-bounds write
    }
}
