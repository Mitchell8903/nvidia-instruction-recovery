// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X, float* Y, float alpha, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        Y[idx] = alpha * X[idx] + Y[idx];
    }
    __syncthreads(); // This will cause threads with odd threadIdx.x to miss the barrier
}
