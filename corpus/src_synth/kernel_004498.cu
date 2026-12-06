// task: Warp-level Odd-Even Transposition sort for 32 int elements
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[0:N] - input/output array of integers, N must be a power of 2
// bounds: N > 0, N is a power of 2
// launch: N threads per block, any grid size

__device__ void odd_even_transposition_step(int* A, int N) {
    const int tid = threadIdx.x;
    if (tid < N) {
        if ((tid & 1) == 0) { // even index
            if (tid + 1 < N && A[tid] > A[tid + 1]) {
                int temp = A[tid];
                A[tid] = A[tid + 1];
                A[tid + 1] = temp;
            }
        } else { // odd index
            if (tid - 1 >= 0 && A[tid] < A[tid - 1]) {
                int temp = A[tid];
                A[tid] = A[tid - 1];
                A[tid - 1] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* A, int N) {
    __shared__ int s_A[32];

    // Load data into shared memory
    const int tid = threadIdx.x;
    s_A[tid] = A[tid];
    // Removed the syncthreads() here

    // Perform odd-even transposition sort
    for (int step = 0; step < 5; ++step) {
        odd_even_transposition_step(s_A, N);
        __syncthreads();
    }

    // Write result back to global memory
    A[tid] = s_A[tid];
}
