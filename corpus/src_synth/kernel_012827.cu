// task: Vector absolute value (C[i]=abs(A[i]))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input vector, C - output vector, N - number of elements in the vectors
// bounds: 0 <= i < N for all valid indices i
// launch: Grid-stride loop over the range [0, N-1]
extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = fabs(A[idx]);
    }
}
