// task: Sort `int` array using a specific register-based sorting network per thread (size 4)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to int array
// bounds: data is not null, size >= gridDim.x * blockDim.x * 4
// launch: one block of threads, each thread sorts a segment of 4 elements

__device__ void sort4(int* data) {
    __shared__ int sdata[4];
    
    // Load data into shared memory
    int idx = threadIdx.x;
    sdata[idx] = data[idx * 4 + threadIdx.x];
    __syncthreads();
    
    // Bubble sort using registers
    for (int i = 0; i < 3; ++i) {
        if (sdata[idx] > sdata[(idx + 1) % 4]) {
            int temp = sdata[idx];
            sdata[idx] = sdata[(idx + 1) % 4];
            sdata[(idx + 1) % 4] = temp;
        }
        __syncthreads();
    }
    
    // Write sorted data back to global memory
    data[idx * 4 + threadIdx.x + 1] = sdata[idx]; // OOB WRITE
}

extern "C" __global__ void kernel_entry(int* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 4 >= size) return; // Bounds check
    
    sort4(&data[idx * 4]);
}
