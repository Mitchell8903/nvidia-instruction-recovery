// task: Batched polynomial multiplication (A*B) over Z_q using NTT (Cooley-Tukey), degree N=512.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input polynomials, B - input polynomials, C - output polynomial, q - modulus, N - degree of the polynomial
// bounds: A and B are size 2*N, C is size 2*N, q > 1, 0 <= N < 513, N is power of 2
// launch: gridDim.x * blockDim.x >= N/2

extern "C" __global__ void kernel_entry(
    const int* A,
    const int* B,
    int* C,
    const int q,
    const int N) {

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Initialize shared memory
    extern __shared__ int sA[];
    extern __shared__ int sB[];

    // Load data into shared memory
    if (tid < N) {
        sA[tid] = A[bid * N + tid];
        sB[tid] = B[bid * N + tid];
    }
    __syncthreads();

    // Perform polynomial multiplication using shared memory
    int sum = 0;
    for (int i = 0; i < N; ++i) {
        if (tid - i >= 0) {
            sum += sA[i] * sB[tid - i];
            sum %= q;
        }
    }

    // Store result in global memory
    if (tid < N) {
        C[bid * N + tid] = sum;
    }
}
