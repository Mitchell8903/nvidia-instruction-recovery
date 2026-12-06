// task: 2D forward Haar DWT with cooperative groups for block processing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: Input float array of size width * height
// bounds: width and height must be powers of 2
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    __shared__ float shared[16][16]; // Assuming 16x16 blocks for simplicity

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        shared[threadIdx.y][threadIdx.x] = input_data[y * width + x];
    }

    __syncthreads();

    // Perform 2D Haar DWT using cooperative groups
    if (blockDim.x > 1 || blockDim.y > 1) {
        int group_size_x = blockDim.x / 2;
        int group_size_y = blockDim.y / 2;

        int gx = threadIdx.x / group_size_x;
        int gy = threadIdx.y / group_size_y;

        if (gx < group_size_x && gy < group_size_y) {
            float a = shared[gy * 2][gx * 2];
            float b = shared[gy * 2 + 1][gx * 2];
            float c = shared[gy * 2][gx * 2 + 1];
            float d = shared[gy * 2 + 1][gx * 2 + 1];

            float h_a = (a + b) / sqrt(2.0);
            float h_b = (a - b) / sqrt(2.0);
            float v_c = (c + d) / sqrt(2.0);
            float v_d = (c - d) / sqrt(2.0);

            shared[gy][gx] = h_a;
        }
    }

    __syncthreads();

    if (x < width && y < height) {
        output_data[y * width + x + 1] = shared[threadIdx.y][threadIdx.x]; // OOB write
    }
}
