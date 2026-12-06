// task: Build DoG pyramid (float32, iterate over scales, fused blur and difference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image, output: output pyramid, scales: scale factors for each level
// bounds: input must be 2D, scales must be monotonically increasing
// launch: grid stride loop over scales, block size of (16, 16)
extern "C" __global__ void kernel_entry(float* input, float* output, const float* scales, int width, int height, int num_scales) {
    int scale_idx = blockIdx.x;
    if (scale_idx >= num_scales) return;

    float scale = scales[scale_idx];
    int scaled_width = static_cast<int>(width * scale);
    int scaled_height = static_cast<int>(height * scale);

    // Allocate shared memory for blur kernel
    __shared__ float shared_input[16][16 + 2]; // extra space for boundary conditions

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load input data into shared memory with boundary conditions
    if (x < width && y < height) {
        shared_input[threadIdx.y][threadIdx.x + 1] = input[y * width + x];
    } else {
        shared_input[threadIdx.y][threadIdx.x + 1] = 0.0f;
    }

    // Apply blur and difference kernel
    if (x < scaled_width && y < scaled_height) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                sum += shared_input[threadIdx.y + i][threadIdx.x + 1 + j] * 0.25f;
            }
        }
        output[y * scaled_width + x] = input[y * width + x] - sum;
    }
}
