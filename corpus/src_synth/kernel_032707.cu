// task: Multi-objective optimization (float, Pareto front calculation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform some computations here
    float a = A[idx];
    float b = B[idx];
    C[idx] = a * b;  // Example operation

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
