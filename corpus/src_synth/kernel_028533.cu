// task: Broadcast a float vector to all columns of a matrix and add it
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vec: broadcast vector, mat: matrix, out: output matrix
// bounds: vec.size() <= 1024, mat.rows * mat.cols <= 32 * 1024 * 1024
// launch: <<< (mat.cols + 1023) / 1024, 1024 >>>, grid stride loop for matrix cols

extern "C" __global__ void kernel_entry(float* vec, float* mat, float* out, int rows, int cols) {
    __shared__ float s_vec[1024];
    
    // Load vector into shared memory
    int vec_idx = threadIdx.x;
    if (vec_idx < 1024) {
        s_vec[threadIdx.x] = vec[vec_idx % 1024];
    }
    __syncthreads();
    
    // Each thread processes a column of the matrix
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    
    // Process each row in the current column
    for (int row = 0; row < rows; ++row) {
        out[row * cols + col + 1] = mat[row * cols + col] + s_vec[threadIdx.x]; // Out-of-bounds write
    }
}
