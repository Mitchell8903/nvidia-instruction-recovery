// task: Compute N null space projections for redundancy resolution in IK (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   X - input matrix (MxN float), Y - output matrix (NxN float), M - number of rows, N - number of columns
// bounds: M >= N
// launch: gridDim.x * blockDim.x >= N

__device__ __forceinline__ float dotProduct(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

__device__ __forceinline__ void axpy(float* x, float* y, float alpha, int size) {
    for (int i = 0; i < size; ++i) {
        y[i] -= alpha * x[i];
    }
}

extern "C" __global__ void kernel_entry(float* X, float* Y, int M, int N) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += dotProduct(&X[i], &X[n], M);
    }
    Y[n] = -sum / X[n + n * M]; // OOB read here: X[n + n * M] should be X[n + n * M + 1]
}
