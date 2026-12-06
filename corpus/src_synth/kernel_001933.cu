// task: Broadcast a vector to a 2D matrix (duplicate column) for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vec - input vector, mat - output matrix, width - width of the matrix, height - height of the matrix
// bounds: vec must have at least width elements; mat must be able to hold width * height elements
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* vec, float* mat, int width, int height) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < width) {
        for (int row = 0; row < height; ++row) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            mat[row * width + col] = vec[col];
        }
    }
}
