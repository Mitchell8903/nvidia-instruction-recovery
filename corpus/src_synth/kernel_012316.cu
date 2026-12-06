// task: Symmetric difference of two int arrays, storing elements and source (A only or B only).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: output array, size: number of elements in A and B
// bounds: both arrays are at least 'size' elements long
// launch: one block per element, with enough shared memory to hold two elements

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    int a_val = A[idx];
    int b_val = B[idx];

    // Check if elements are in symmetric difference
    if ((a_val != b_val)) {
        C[idx] = a_val;  // Store element from A only
    } else {
        C[idx] = -1;     // Special value indicating no difference
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
