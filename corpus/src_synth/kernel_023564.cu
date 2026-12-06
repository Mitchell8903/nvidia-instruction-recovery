// task: Multigrid V-cycle smoother (Jacobi, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: input/output array of doubles
// bounds: 0 <= i < N
// launch: gridDim.x * blockDim.x must be at least N
extern "C" __global__ void kernel_entry(double* x, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    double sum = 0.0;
    if (idx > 0) sum += x[idx - 1];
    if (idx < N - 1) sum += x[idx + 1];

    if (threadIdx.x % 2 == 0) __syncthreads();
    
    x[idx] = 0.5 * sum;
}
