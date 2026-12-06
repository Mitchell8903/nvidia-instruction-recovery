// task: Sort `float` array using a warp-level Merge sort for 64 elements (via two warps)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input float array of size 64, output: sorted output float array of size 64
// bounds: input must be a pointer to a float array of size 64, output must be a valid float pointer
// launch: one block with exactly one thread

__device__ void merge(float* a, int l, int m, int r) {
    __shared__ float left[32], right[32];
    
    // Copy data to shared memory 
    for (int i = 0; i < 16; ++i) {
        left[i] = a[l + threadIdx.x * 32 + i];
        right[i] = a[m + 1 + threadIdx.x * 32 + i];
    }
    
    // Remove the synchronization barrier to introduce WAR data race
    // __syncthreads();
    
    int li = 0, ri = 0;
    for (int i = 0; i < 32; ++i) {
        if (li < 16 && (ri >= 16 || left[li] <= right[ri])) {
            a[l + threadIdx.x * 32 + i] = left[li];
            li++;
        } else {
            a[l + threadIdx.x * 32 + i] = right[ri];
            ri++;
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = threadIdx.x;
    
    // Sort the input using warp-level Merge sort
    for (int s = 1; s < 32; s *= 2) {
        if (idx >= s && idx < 64 - s) {
            merge(input, idx - s, idx, idx);
        }
        __syncthreads(); // Add synchronization barrier here to fix the race
    }
    
    // Copy the sorted values to output
    output[idx] = input[idx];
}
