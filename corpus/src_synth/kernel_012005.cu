// task: Difference of two sorted double arrays (A \ B) with warp-level processing.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to sorted double array 1, B - pointer to sorted double array 2
// bounds: A and B are sorted arrays, lengths of A and B are known
// launch: One block per warp (32 threads), one thread per element in A

extern "C" __global__ void kernel_entry(double* A, double* B, double* result, int lenA, int lenB) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= lenA) return;

    __shared__ double s_A[32];
    s_A[tid] = A[tid];
    __syncthreads();

    int j = 0;
    for (int i = 0; i < lenB && B[i] <= s_A[tid]; ++i) {
        if (B[i] == s_A[tid]) {
            j = 1;
            break;
        }
    }

    // Injected vulnerability: atomic operation replaced with non-atomic write
    result[tid] = s_A[tid];
}
