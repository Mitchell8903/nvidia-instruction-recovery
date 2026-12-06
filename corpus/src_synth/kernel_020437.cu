// task: Solve generalized eigenvalue problem F C = S C E for a small matrix block using GPU-optimized solver.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   F - input matrix of type float, size NxN
//         C - input matrix of type float, size NxN
//         S - output matrix of type float, size NxN
//         E - output vector of type float, size N
// bounds: N must be a multiple of 32 and less than or equal to 1024
// launch: grid dim = (block.x * block.y), block dim = (32, 32)
extern "C" __global__ void kernel_entry(float* F, float* C, float* S, float* E) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Shared memory for matrices and vector
    __shared__ float F_shared[32][32];
    __shared__ float C_shared[32][32];
    __shared__ float S_shared[32][32];
    __shared__ float E_shared[32];

    // Initialize shared memory
    F_shared[threadIdx.y][threadIdx.x] = 0.0f;
    C_shared[threadIdx.y][threadIdx.x] = 0.0f;
    S_shared[threadIdx.y][threadIdx.x] = 0.0f;
    E_shared[threadIdx.x] = 0.0f;

    __syncthreads();

    // Load data into shared memory
    if (idx < N) {
        F_shared[threadIdx.y][threadIdx.x] = F[idx * N + idx];
        C_shared[threadIdx.y][threadIdx.x] = C[idx * N + idx];
        S_shared[threadIdx.y][threadIdx.x] = 0.0f;
        E_shared[threadIdx.x] = 1.0f;
    }

    // Perform the generalized eigenvalue problem F C = S C E
    for (int k = 0; k < N; ++k) {
        float sum_F = 0.0f, sum_C = 0.0f;
        for (int j = 0; j < 32; ++j) {
            sum_F += F_shared[threadIdx.y][j] * C_shared[j][threadIdx.x];
            sum_C += C_shared[threadIdx.y][j] * E_shared[j];
        }
        __syncthreads();

        if (idx == k) {
            S_shared[threadIdx.y][threadIdx.x] = sum_F / sum_C;
            E_shared[threadIdx.x] = S_shared[threadIdx.y][threadIdx.x];
        }

        // Removed the synchronization barrier here
    }

    // Write result back to global memory
    if (idx < N) {
        S[idx * N + idx] = S_shared[threadIdx.y][threadIdx.x];
        E[idx] = E_shared[threadIdx.x];
    }
}
