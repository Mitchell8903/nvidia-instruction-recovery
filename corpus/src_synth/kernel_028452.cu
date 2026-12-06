// task: Compute float L2 distance using shared memory for intermediate differences
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - pointer to the first vector, b - pointer to the second vector, n - length of vectors
// bounds: n > 0, a and b are valid pointers for at least n elements
// launch: grid size (1, 1, 1), block size (n, 1, 1)

__device__ float l2_distance(float* a, float* b, int n) {
    __shared__ float s_diffs[1];
    
    // Initialize shared memory to zero
    if (threadIdx.x == 0) {
        s_diffs[0] = 0.0f;
    }
    __syncthreads();
    
    // Compute the difference and square it
    float diff = a[threadIdx.x] - b[threadIdx.x];
    float diff_squared = diff * diff;
    
    // Accumulate the sum of squares in shared memory without atomicAdd
    if (threadIdx.x < n) {
        s_diffs[0] += diff_squared;  // WAW race introduced here
    }
    __syncthreads();
    
    return s_diffs[0];
}

extern "C" __global__ void kernel_entry(float* a, float* b, int* result, int n) {
    *result = (int)l2_distance(a, b, n);
}
