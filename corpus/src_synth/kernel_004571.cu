// task: Sort `int` array using a warp-level selection sort for block-local sorting
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array to be sorted, n - number of elements in the array
// bounds: n is a multiple of warp size (32)
// launch: 1 block, 32 threads

extern "C" __global__ void kernel_entry(int* arr, int n) {
    __shared__ int shared[32];
    
    // Load data into shared memory
    int tid = threadIdx.x;
    if (tid < n) {
        shared[tid] = arr[tid];
    }
    __syncthreads();

    // Warp-level selection sort
    for (int s = 16; s > 0; s >>= 1) {
        // Removed the second __syncthreads() to introduce WAR data race
        if (tid < s) {
            int other_tid = tid + s;
            if (other_tid < n && shared[tid] > shared[other_tid]) {
                int tmp = shared[tid];
                shared[tid] = shared[other_tid];
                shared[other_tid] = tmp;
            }
        }
    }

    // Write sorted data back to global memory
    __syncthreads();  // Added a synchronization barrier here
    if (tid < n) {
        arr[tid] = shared[tid];
    }
}
