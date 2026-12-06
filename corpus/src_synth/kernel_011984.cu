// task: Intersection of two sorted long long arrays, optimized for L2 cache.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - first sorted array, B - second sorted array, C - output array
// bounds: Both A and B have at least size n.
// launch: Launch with grid size 1, block size (n + 255) / 256

extern "C" __global__ void kernel_entry(const long long* A, const long long* B, long long* C, int n) {
    extern __shared__ long long sharedA[];
    extern __shared__ long long sharedB[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (idx <= n) {  // Remove bounds check here
        sharedA[tid] = A[idx];
        sharedB[tid] = B[idx];
    }
    __syncthreads();

    int i = 0, j = 0;
    while (i < n && j < n) {
        if (sharedA[i] < sharedB[j]) {
            i++;
        } else if (sharedA[i] > sharedB[j]) {
            j++;
        } else {
            C[blockIdx.x * blockDim.x + tid] = sharedA[i];
            i++;
            j++;
            // Break early to avoid writing duplicates
            break;
        }
    }

    __syncthreads();
}
