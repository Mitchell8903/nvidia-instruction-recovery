// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) complex<double>
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* alpha, double* X, double* Y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    // Injected WAW data race
    Y[i] = 2.0 * X[i];  // Replaced atomicAdd with a plain write
}
