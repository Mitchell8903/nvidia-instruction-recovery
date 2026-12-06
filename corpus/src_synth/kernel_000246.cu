// task: Matrix-matrix product (C=A*B) float, C with leading dimension stride
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, MxK
//         B - input matrix, KxN
//         C - output matrix, MxN
//         M - number of rows in A and C
//         N - number of columns in B and C
//         K - number of columns in A and rows in B
// bounds: A, B, and C are properly allocated with the given dimensions
// launch: grid size (M/32 + 1) x (N/32 + 1), block size 32x32

__device__ float dotProduct(float* a, float* b, int k) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;

    if (row < M && col < N) {
        float cValue = 0.0f;
        for (int k = 0; k <= K; k += 8) { // Change to <=
            __shared__ float AShared[32][8];
            __shared__ float BShared[32][8];

            int aIndex = row * K + k;
            int bIndex = k * N + col;

            if (k < K) {
                AShared[threadIdx.y][threadIdx.x / 4] = A[aIndex + threadIdx.x % 4];
                BShared[threadIdx.y][threadIdx.x / 4] = B[bIndex + threadIdx.y];
            }

            __syncthreads();

            for (int i = 0; i < 8; ++i) {
                cValue += AShared[threadIdx.y][i] * BShared[i][threadIdx.x / 4];
            }

            __syncthreads();
        }
        C[row * N + col] = cValue;
    }
}
