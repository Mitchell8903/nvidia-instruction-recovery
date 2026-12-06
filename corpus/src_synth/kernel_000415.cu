// task: Vector AXPY with integer type (Y[i]=alpha*X[i]+Y[i]) int
// injection_type: safe

#include <cuda_runtime.h>

// args:   alpha - scaling factor for vector X, X - input vector, Y - output vector, N - number of elements
// bounds: 0 <= i < N
// launch: grid stride loop with bounds check

extern "C" __global__ void kernel_entry(int alpha, int* X, int* Y, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    Y[idx] = alpha * X[idx] + Y[idx];
}
