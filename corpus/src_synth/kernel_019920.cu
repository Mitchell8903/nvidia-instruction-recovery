// task: Compute Frobenius norm of a matrix (double, reduction).
// injection_type: safe

#include <cuda_runtime.h>

__device__ double square(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const double* A, double* result, int M, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        extern __shared__ double sharedMem[];
        double sum = 0.0;
        for (int i = col; i < N; i += blockDim.x) {
            sum += square(A[row * N + i]);
        }
        sharedMem[threadIdx.x] = sum;
        __syncthreads();

        int s = blockDim.x / 2;
        while (s > 0) {
            if (threadIdx.x < s) {
                sharedMem[threadIdx.x] += sharedMem[threadIdx.x + s];
            }
            __syncthreads();
            s >>= 1;
        }

        if (threadIdx.x == 0) {
            atomicAdd(result, sharedMem[0]);
        }
    }
}
