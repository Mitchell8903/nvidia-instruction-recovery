// task: Symmetric difference of two sorted arrays of (char, char) tuples.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to the first sorted array of (char, char) tuples
//         B - pointer to the second sorted array of (char, char) tuples
//         m - number of elements in the first array
//         n - number of elements in the second array
// bounds: A and B are sorted arrays; m and n are non-negative integers
// launch: m * n grid with 1 block per element pair

extern "C" __global__ void kernel_entry(const char* A, const char* B, int m, int n) {
    int ai = blockIdx.x / n;
    int bi = blockIdx.y;
    if (ai >= m || bi >= n) return;

    int idx = ai * n + bi;
    char a1 = A[2 * ai];
    char a2 = A[2 * ai + 1];
    char b1 = B[2 * bi];
    char b2 = B[2 * bi + 1];

    if (a1 != b1 && a2 != b2) {
        // Both elements are different, store both
        // Assuming output buffer is large enough to hold all unique pairs
        // and the caller will handle storing these values.
        // For simplicity, we just write to global memory here.
        extern __shared__ char shared[3];
        shared[0] = a1;
        shared[1] = a2;  // OOB WRITE: should be shared[1] = b1;
        shared[2] = b1;
        __syncthreads();
    }
}
