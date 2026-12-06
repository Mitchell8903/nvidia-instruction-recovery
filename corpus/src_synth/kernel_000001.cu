// task: Vector add (C[i]=A[i]+B[i]) double
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: A, B, and C must be at least N elements long
// launch: Grid size: (N+255)/256, Block size: 256

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx];  // Removed __syncthreads()
        C[idx] += B[idx];  // Race condition here
    }
}
