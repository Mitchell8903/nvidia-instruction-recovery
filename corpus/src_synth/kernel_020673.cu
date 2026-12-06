// task: Compute the nuclear contribution to the spin-orbit coupling matrix, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double f(double a, double b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(double* A, double* B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double sum = 0.0;
    for (long long j = 0; j < N; ++j) {
        sum += f(A[i], A[j]);
    }
    __syncthreads(); // Removed
    B[i] = sum;
}
