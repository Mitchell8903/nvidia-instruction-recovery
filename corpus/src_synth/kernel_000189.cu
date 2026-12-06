// task: Rank-1 update (C=C + alpha*X*Y^T) double
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *C, const double *X, const double *Y, long long N, double alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        C[idx] = X[idx] * Y[idx];  // Remove atomicAdd and replace with plain non-atomic write
    }
}
