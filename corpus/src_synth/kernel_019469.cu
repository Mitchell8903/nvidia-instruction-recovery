// task: Compute image energy using gradients and pixel values (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_data - pointer to input image data
//         grad_x   - pointer to output gradient in x direction
//         grad_y   - pointer to output gradient in y direction
// bounds: width and height are positive integers
// launch: 1D grid with block size equal to width, 1D block with 1 thread per element
extern "C" __global__ void kernel_entry(float* img_data, float* grad_x, float* grad_y, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const long long idx_center = static_cast<long long>(y) * width + x;
    float img_value_center = img_data[idx_center];

    __syncthreads();

    float grad_x_val = 0.0f;
    if (x > 0) {
        const long long idx_left = idx_center - 1;
        float img_value_left = img_data[idx_left];
        grad_x_val -= img_value_left;
    }

    if (x < width - 1) {
        const long long idx_right = idx_center + 1;
        float img_value_right = img_data[idx_right];
        grad_x_val += img_value_right;
    }

    __syncthreads();

    grad_x[idx_center] = grad_x_val / 2.0f;

    __syncthreads();

    float grad_y_val = 0.0f;
    if (y > 0) {
        const long long idx_up = idx_center - width;
        float img_value_up = img_data[idx_up];
        grad_y_val -= img_value_up;
    }

    if (y < height - 1) {
        const long long idx_down = idx_center + width;
        float img_value_down = img_data[idx_down];
        grad_y_val += img_value_down;
    }

    __syncthreads();

    grad_y[idx_center] = grad_y_val / 2.0f;
}
