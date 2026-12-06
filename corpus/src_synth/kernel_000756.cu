// task: Sparse matrix inversion (e.g., block diagonal inverse) (float, BSR)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input sparse matrix in BSR format, x - input vector, y - output vector
// bounds: A dimensions are known, x and y are size of block
// launch: gridDim.x = number of blocks along row direction; blockDim.x = number of threads per block

__device__ float bsriInverseBlock(float* A_block) {
    float det = A_block[0] * A_block[3] - A_block[1] * A_block[2];
    if (det == 0.0f) return 0.0f; // Avoid division by zero

    float inv_det = 1.0f / det;
    float invA[4] = {
        A_block[3] * inv_det, -A_block[1] * inv_det,
        -A_block[2] * inv_det, A_block[0] * inv_det
    };
    return invA[0];
}

extern "C" __global__ void kernel_entry(float* A, float* x, float* y, int block_dim, int num_blocks) {
    int row = blockIdx.x;
    int col = blockIdx.y;

    if (row >= num_blocks || col >= num_blocks) return; // Bounds check

    float invA_block = bsriInverseBlock(&A[block_dim * row * block_dim + block_dim * col]);
    atomicAdd(&y[row * block_dim + col], x[row * block_dim + col] * invA_block); // No out-of-bounds read
}
