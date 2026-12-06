// task: Element-wise add (C[i]=A[i]+B[i]), double precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A, B, and C are of equal length n
// launch: gridDim.x * blockDim.x >= n

__device__ double add(double a, double b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const double* A, const double* B, double* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) {  // Divergent condition
            __syncthreads();
        }
        C[idx] = add(A[idx], B[idx]);
    }
}
