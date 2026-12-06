// task: Compute inverse of covariance matrix (precision matrix) for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input covariance matrix, N - number of elements per row/column
// bounds: A is a square matrix with size N x N, each element is a float
// launch: grid stride loop, block size 16x16

__device__ void inverseCovariance(float* A, int N) {
    __shared__ float sharedA[16][16];
    
    // Load data into shared memory with bounds checking
    for (int row = blockIdx.y * blockDim.y + threadIdx.y; row < N; row += blockDim.y * gridDim.y) {
        for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < N; col += blockDim.x * gridDim.x) {
            if (row < N && col < N) {
                sharedA[threadIdx.y][threadIdx.x] = A[row * N + col];
            } else {
                sharedA[threadIdx.y][threadIdx.x] = 0.0f;
            }
        }
    }

    // Remove the syncthreads here
    // __syncthreads();

    // Compute inverse using LU decomposition (simplified for demonstration)
    float pivot, temp;
    for (int k = 0; k < N; ++k) {
        pivot = sharedA[k][k];
        if (pivot == 0.0f) return; // Singular matrix

        for (int j = 0; j < N; ++j) {
            sharedA[k][j] /= pivot;
        }

        for (int i = k + 1; i < N; ++i) {
            temp = sharedA[i][k];
            for (int j = 0; j < N; ++j) {
                sharedA[i][j] -= temp * sharedA[k][j];
            }
        }
    }

    // Add the syncthreads here
    __syncthreads();

    // Compute the inverse
    float inv;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            inv = 0.0f;
            for (int k = 0; k < N; ++k) {
                if (k == j) inv += sharedA[i][k];
            }
            A[i * N + j] = inv;
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, int N) {
    inverseCovariance(A, N);
}
