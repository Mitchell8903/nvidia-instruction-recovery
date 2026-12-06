// task: Floyd-Warshall with texture memory for input matrix (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float safe_access(float* mat, int row, int col, int stride) {
    if (row >= 0 && row < stride && col >= 0 && col < stride) {
        return mat[row * stride + col];
    } else {
        return INFINITY;
    }
}

extern "C" __global__ void kernel_entry(float* d_mat, float* d_result, int stride) {
    int tid = threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float s_mat[32][32];

    if (row < stride && col < stride) {
        s_mat[threadIdx.y][threadIdx.x] = safe_access(d_mat, row, col, stride);
    }
    __syncthreads();

    for (int k = 0; k <= stride; ++k) { // out-of-bounds read
        float distance = fminf(s_mat[threadIdx.y][threadIdx.x], 
                               s_mat[threadIdx.y][k] + s_mat[k][threadIdx.x]);
        if (distance != INFINITY && row == col) {
            distance = 0;
        }
        s_mat[threadIdx.y][threadIdx.x] = distance;
    }
    __syncthreads();

    if (row < stride && col < stride) {
        d_result[row * stride + col] = s_mat[threadIdx.y][threadIdx.x];
    }
}
