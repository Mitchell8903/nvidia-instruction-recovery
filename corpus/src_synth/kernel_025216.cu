// task: General: Update a global counter using `atomicAdd` for `int` values
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   counter (pointer to int), increment (int)
// bounds: None
// launch: grid-stride loop, no bounds checking required

extern "C" __global__ void kernel_entry(int* counter, int increment) {
    __shared__ int shared_counter;
    
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index == 0) {
        shared_counter = *counter;
    }
    __syncthreads();
    
    atomicAdd(&shared_counter, increment);
    
    if (threadIdx.x == 0) {
        *counter = shared_counter; // Out-of-bounds write here
    }
}
