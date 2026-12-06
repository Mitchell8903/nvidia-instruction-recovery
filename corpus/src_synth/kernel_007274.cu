// task: Assemble local stiffness matrix for implicit solver (float, using shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: output stiffness matrix (local), i: row index, j: col index, N: size of matrix
// bounds: 0 <= i < N, 0 <= j < N
// launch: N x N threads per block

__device__ float calculate_stiffness(float u_i, float u_j, float dx) {
    return (u_i - u_j) / dx;
}

extern "C" __global__ void kernel_entry(float* A, int i, int j, int N, float dx) {
    // Shared memory for local stiffness matrix elements
    __shared__ float shared_A[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float u_i = A[row * N + i];
        float u_j = A[col * N + j];

        // Calculate stiffness and store in shared memory
        float stiffness = calculate_stiffness(u_i, u_j, dx);
        int shared_row = threadIdx.y;
        int shared_col = threadIdx.x;

        if (row < col) {
            shared_A[shared_row][shared_col] = stiffness; // Symmetric matrix
            shared_A[shared_col][shared_row] = stiffness;
        } else if (row == col) {
            shared_A[shared_row][shared_col] = 1.0f;
        }
    }

    // Remove __syncthreads() here to introduce WAR data race
    //__syncthreads();

    // Copy from shared to global memory
    if (row < N && col < N) {
        int dst_row = blockIdx.y * blockDim.y + threadIdx.y;
        int dst_col = blockIdx.x * blockDim.x + threadIdx.x;

        if (dst_row >= row && dst_col >= col) {
            A[dst_row * N + dst_col] = shared_A[threadIdx.y][threadIdx.x];
        }
    }
}
