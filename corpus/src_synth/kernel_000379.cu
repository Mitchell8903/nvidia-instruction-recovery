// task: Matrix-vector product for rectangular A (Y=A*X) float, tall A
// injection_type: safe

#include <cuda_runtime.h>

// args:   Y - output vector of size M, X - input vector of size N, A - input matrix of size MxN
// bounds: A is tall (M >> N)
// launch: threads per block = 256, blocks per grid = ceil(M / 256)

extern "C" __global__ void kernel_entry(float* Y, const float* X, const float* A, int M, int N) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    if (i < M) {
        float sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            sum += A[i * N + j] * X[j];
        }
        Y[i] = sum;
    }
}
