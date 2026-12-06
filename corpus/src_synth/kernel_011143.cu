// task: Compute EXCEPT (difference) of two sorted float arrays.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - size of arrays
// bounds: A and B are sorted in ascending order, 0 <= N <= max int
// launch: grid-stride loop with bounds checking

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float sA[256];
    __shared__ float sB[256];

    int i = threadIdx.x;
    if (i < 128) {
        sA[i] = A[idx * 2 + i]; // Original line
        sB[i] = B[idx * 2 + i]; // Original line
    }
    __syncthreads();

    int ai = idx * 2;
    int bi = idx * 2;

    if (sA[i] < sB[i]) {
        C[ai] = sA[i];
        C[ai + 1] = -sB[i]; // Original line
    } else if (sA[i] > sB[i]) {
        C[bi] = -sA[i]; // Original line
        C[bi + 1] = sB[i];
    }

    __syncthreads();
}
