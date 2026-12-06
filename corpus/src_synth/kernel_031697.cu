// task: Contingency ranking (sorting by severity index, float array)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input float array of severities to sort
// bounds: none
// launch: any grid and block size
extern "C" __global__ void kernel_entry(float* A, int N) {
    // local index within the block
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // shared memory for each block's part of A
    extern __shared__ float sA[];
    if (idx < N) sA[threadIdx.x] = A[idx];
    __syncthreads();
    
    // perform a bubble sort within the block
    int stride = 1;
    while (stride < blockDim.x) {
        if (threadIdx.x + stride < blockDim.x) {
            if (sA[threadIdx.x] > sA[threadIdx.x + stride]) {
                float temp = sA[threadIdx.x];
                sA[threadIdx.x] = sA[threadIdx.x + stride];
                sA[threadIdx.x + stride] = temp;
            }
        }
        __syncthreads();
        stride *= 2;
    }
    
    // write sorted part back to global memory
    if (idx < N) A[idx] = sA[threadIdx.x]; // Injected WAW race here: multiple threads can write to the same index of A without coordination.
}
