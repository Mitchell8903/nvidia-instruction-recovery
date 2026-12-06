// task: Calculate Sobel Y gradient for float image
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input image data, out_grad_y: output gradient data
// bounds: gridDim.x * blockDim.x must match the width of the input image
//         gridDim.y * blockDim.y must match the height of the input image
// launch: at least one block per row; blocks can be wider than one pixel

extern "C" __global__ void kernel_entry(const float* in_data, float* out_grad_y) {
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const float* row_above = in_data + (y - 1) * width;
        const float* current_row = in_data + y * width;
        const float* row_below = in_data + (y + 1) * width;

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        out_grad_y[y * width + x] = 
            (-1.0f * (row_above[x - 1] + row_above[x] + row_above[x + 1]) +
             1.0f * (row_below[x - 1] + row_below[x] + row_below[x + 1]));
    }
}
