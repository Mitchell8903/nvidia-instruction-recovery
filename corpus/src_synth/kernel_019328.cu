// task: Compute image gradients (float, Sobel filter Y direction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_ptr: input image data, rows: number of rows, cols: number of columns
// bounds: rows > 1, cols > 3
// launch: gridDim.x = (cols + 2) / 32, blockDim.x = min(32, cols)

extern "C" __global__ void kernel_entry(float* img_ptr, int rows, int cols) {
    __shared__ float shared_img[32][4];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x * 3 + threadIdx.x * 3;

    // Load image data into shared memory
    if (row >= rows || col >= cols - 2) {
        shared_img[threadIdx.y][threadIdx.x] = 0.0f;
        shared_img[threadIdx.y][threadIdx.x + 1] = 0.0f;
        shared_img[threadIdx.y][threadIdx.x + 2] = 0.0f;
    } else {
        shared_img[threadIdx.y][threadIdx.x] = img_ptr[(row * cols) + col];
        shared_img[threadIdx.y][threadIdx.x + 1] = img_ptr[(row * cols) + (col + 1)];
        shared_img[threadIdx.y][threadIdx.x + 2] = img_ptr[(row * cols) + (col + 2)];
    }

    // Compute gradient in Y direction using Sobel filter
    if (row < rows && col < cols - 2) {
        float grad_y = 
            (-1.0f * shared_img[threadIdx.y][threadIdx.x]) +
            (1.0f * shared_img[threadIdx.y][threadIdx.x + 2]);
        img_ptr[(row * cols) + (col + 1)] = grad_y;
    }
}
