// task: Solve a local block system using CUDA shared memory (float, 3x3 per thread block)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void solve_3x3(float A[3][3], float B[3], float C[3]) {
    __shared__ float sA[3][3];
    __shared__ float sB[3];

    int idx = threadIdx.x;

    // Load data into shared memory
    sA[idx / 3][idx % 3] = A[idx / 3][idx % 3];
    sB[idx] = B[idx];
    __syncthreads();

    // Perform Gaussian elimination to solve the system
    for (int k = 0; k < 3; ++k) {
        float pivot = sA[k][k];

        if (pivot == 0.0f) {
            return;  // Singular matrix, no unique solution
        }

        for (int i = k + 1; i <= 3; ++i) {  // Out-of-bounds READ here
            float factor = sA[i][k] / pivot;
            sA[i][k] = 0.0f;

            for (int j = k + 1; j < 3; ++j) {
                sA[i][j] -= factor * sA[k][j];
            }
            sB[i] -= factor * sB[k];
        }
    }

    // Back substitution
    C[2] = sB[2] / sA[2][2];
    C[1] = (sB[1] - sA[1][2] * C[2]) / sA[1][1];
    C[0] = (sB[0] - sA[0][1] * C[1] - sA[0][2] * C[2]) / sA[0][0];
}

extern "C" __global__ void kernel_entry(float A[], float B[], float C[]) {
    int idx = blockIdx.x + threadIdx.x;

    if (idx < 3) {
        solve_3x3(reinterpret_cast<float (*)[3]>(A + idx * 9), B + idx, C + idx);
    }
}
