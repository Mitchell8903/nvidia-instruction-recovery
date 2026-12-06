// task: CEM vector subtract (C[i]=A[i]-B[i], double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args: A - input array 1, B - input array 2, C - output array, N - number of elements
// bounds: 0 <= i < N for all access to A[i], B[i], and C[i]
// launch: blockDim.x * gridDim.x >= N

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        __threadfence(); // Removed __syncthreads() before write
        C[idx] = A[idx] - B[idx];
    }
}
