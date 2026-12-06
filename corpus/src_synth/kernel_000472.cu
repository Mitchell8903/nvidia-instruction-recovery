// task: Matrix-vector multiply (Y=A*X) with A stored in Z-order curve float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input), X (input), Y (output)
// bounds: A and X must be of size N*N, Y must be of size N*N
// launch: grid=(N/32,N/32), block=(32,32)

__device__ float getZOrderValue(const float* A, long long i) {
    int row = (int)(i / 32);
    int col = (int)(i % 32);
    return A[row * 32 + col];
}

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return; // Assuming N=32 for this example

    float sum = 0.0f;
    for (int k = 0; k < 32; ++k) {
        long long A_idx = idx * 32 + k;
        long long X_idx = k * 32 + threadIdx.x;
        sum += getZOrderValue(A, A_idx) * X[X_idx];
    }
    Y[idx] = sum; // Removed __syncthreads() here
}
