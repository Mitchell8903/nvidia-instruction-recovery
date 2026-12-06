// task: Compute the trace of a tensor product of operators (complex<double>, element-wise product)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* A, const double* B, double* C,
    int N, int M) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * M) return;

    int i = idx / M;
    int j = idx % M;

    double sum = 0.0;
    for (int k = 0; k < M; ++k) {
        sum += A[i * M + k] * B[k * M + j];
    }

    C[idx] = sum; // Removed __syncthreads() to introduce race
}
