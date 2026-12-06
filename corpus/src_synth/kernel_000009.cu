// task: Vector scale (B[i]=alpha*A[i]) double
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input vector, B - output vector, alpha - scaling factor, N - number of elements
// bounds: N > 0, A and B are at least N elements long
// launch: grid-stride loop, block size <= N

extern "C" __global__ void kernel_entry(const double* A, double* B, const double& alpha, const int& N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N && threadIdx.x % 2 == 0) { // Divergent condition
        B[i] = alpha * A[i];
        __syncthreads(); // Barrier divergence
    }
}
