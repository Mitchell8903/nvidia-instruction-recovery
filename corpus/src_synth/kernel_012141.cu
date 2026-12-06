// task: Cartesian product of two float arrays, writing pairs to global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input array 1, B: input array 2, C: output array, nA: size of A, nB: size of B
// bounds: none
// launch: grid-stride loop over both arrays

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int nA, int nB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nA * nB) {
        int i = idx / nB;
        int j = idx % nB;
        C[idx + 1] = A[i] * B[j]; // Out-of-bounds write
    }
}
