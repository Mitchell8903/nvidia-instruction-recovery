// task: Compute HOG 9-bin gradient orientation histogram per cell (float32, warp-level reduction)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input image data, width - image width, height - image height, cell_width - cell width, cell_height - cell height
// bounds: width > 0, height > 0, cell_width > 0, cell_height > 0
// launch: (width / cell_width) * (height / cell_height) blocks, 32 threads per block

__device__ float calculate_gradient_orientation(float dx, float dy) {
    return atan2f(dy, dx);
}

extern "C" __global__ void kernel_entry(const float* data, int width, int height, int cell_width, int cell_height, float* output) {
    const int cell_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int cell_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (cell_x >= width / cell_width || cell_y >= height / cell_height) return;

    __shared__ float shared_gradients[32][32];
    shared_gradients[threadIdx.y][threadIdx.x] = 0.0f;
    __syncthreads();

    const int img_cell_x = cell_x * cell_width + threadIdx.x;
    const int img_cell_y = cell_y * cell_height + threadIdx.y;

    if (img_cell_x < width - 1 && img_cell_y < height - 1) {
        float dx = data[(img_cell_y + 1) * width + img_cell_x] - data[img_cell_y * width + img_cell_x];
        float dy = data[img_cell_y * width + img_cell_x + 1] - data[(img_cell_y + 1) * width + img_cell_x + 1];
        shared_gradients[threadIdx.y][threadIdx.x] = calculate_gradient_orientation(dx, dy);
    }

    __syncthreads();

    float histogram[9] = {0.0f};
    for (int i = 0; i < blockDim.x; ++i) {
        for (int j = 0; j < blockDim.y; ++j) {
            const float angle = shared_gradients[i][j];
            int bin = static_cast<int>((angle + M_PI) / (2 * M_PI) * 9);
            if (bin == 9) bin = 0;
            atomicAdd(&histogram[bin], 1.0f);
        }
    }

    __syncthreads();

    output[cell_y * (width / cell_width) + cell_x] = histogram[0];
}
