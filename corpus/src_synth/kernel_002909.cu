// task: Apply Sobel filter to depth buffer for edge detection (float depth_buffer, shared memory tile, float output_edge_strength).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   depth_buffer [input] - pointer to depth buffer in global memory
// bounds: gridDim.x * blockDim.x = width; gridDim.y * blockDim.y = height
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(const float* depth_buffer, const int width, const int height, float* output_edge_strength)
{
    // Shared memory for tile
    extern __shared__ float shared_depth[];

    // Calculate global indices
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Indices in shared memory tile
    int shared_x = threadIdx.x;
    int shared_y = threadIdx.y;

    // Load data into shared memory
    if (x < width && y < height) {
        shared_depth[shared_y * blockDim.x + shared_x] = depth_buffer[y * width + x];
    } else {
        shared_depth[shared_y * blockDim.x + shared_x] = 0.0f; // Out of bounds, set to zero
    }

    // Apply Sobel filter (simplified for demonstration)
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float Gx = shared_depth[(shared_y - 1) * blockDim.x + shared_x - 1] +
                   2.0f * shared_depth[shared_y * blockDim.x + shared_x - 1] +
                   shared_depth[(shared_y + 1) * blockDim.x + shared_x - 1] -
                   shared_depth[(shared_y - 1) * blockDim.x + shared_x + 1] -
                   2.0f * shared_depth[shared_y * blockDim.x + shared_x + 1] -
                   shared_depth[(shared_y + 1) * blockDim.x + shared_x + 1];

        float Gy = shared_depth[(shared_y - 1) * blockDim.x + shared_x - 1] +
                   2.0f * shared_depth[(shared_y - 1) * blockDim.x + shared_x] +
                   shared_depth[(shared_y - 1) * blockDim.x + shared_x + 1] -
                   shared_depth[(shared_y + 1) * blockDim.x + shared_x - 1] -
                   2.0f * shared_depth[(shared_y + 1) * blockDim.x + shared_x] -
                   shared_depth[(shared_y + 1) * blockDim.x + shared_x + 1];

        float edge_strength = sqrt(Gx * Gx + Gy * Gy);
        output_edge_strength[y * width + x] = edge_strength;
    }
}
