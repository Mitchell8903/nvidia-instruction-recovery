// task: Max reduction of `unsigned int` array using `atomicMax`
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   array[] - input unsigned int array, n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop, 1 block, n threads

extern "C" __global__ void kernel_entry(unsigned int* array, unsigned int n) {
    extern __shared__ unsigned int s_data[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        s_data[tid] = array[i];
    } else {
        s_data[tid] = 0u; // Initialize with zero for out-of-bounds indices
    }
    
    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = atomicMax(&s_data[tid], s_data[tid + s]);
        }
        // Removed __syncthreads() here to introduce WAR data race
    }

    // Write result for this block to global memory
    if (tid == 0) {
        array[blockIdx.x] = s_data[0];
    }
}
