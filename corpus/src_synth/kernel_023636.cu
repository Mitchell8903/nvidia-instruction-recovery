// task: Preconditioned Conjugate Gradient (PCG) matrix-vector product with diagonal preconditioner (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input vector (float), A - matrix (float), M - diagonal preconditioner (float), y - output vector (float)
// bounds: x and y must be of size n, A must be of size n*n, M must be of size n
// launch: gridDim.x * blockDim.x >= n

__device__ float dot_product(float* a, float* b, int n) {
    __shared__ float shared_dot[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        shared_dot[tid] = a[i] * b[i];
    } else {
        shared_dot[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_dot[tid] += shared_dot[tid + s];
        }
        __syncthreads();
    }

    return (threadIdx.x == 0) ? shared_dot[0] : 0.0f;
}

__device__ float axpy(float* a, float* x, float y, int n) {
    __shared__ float shared_axpy[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        shared_axpy[tid] = a[i] + y * x[i];
    } else {
        shared_axpy[tid] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_axpy[tid] += shared_axpy[tid + s];
        }
        __syncthreads();
    }

    return (threadIdx.x == 0) ? shared_axpy[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* x, float* A, float* M, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        float sum = 0.0f;
        for (int j = 0; j <= n; ++j) { // Out-of-bounds write: change "<" to "<="
            sum += A[i * n + j] * x[j];
        }
        y[i] = M[i] * sum;
    }
}
