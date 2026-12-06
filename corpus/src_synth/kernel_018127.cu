// task: Compute image gradient magnitude (float32, using L1 norm |Gx|+|Gy|)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image_data: input 2D image data, width: width of the image, height: height of the image
// bounds: width > 0, height > 0, input_image_data is accessible within grid-stride loop bounds
// launch: (width+31)/32 * (height+31)/32, blocks, 32 threads per block

extern "C" __global__ void kernel_entry(float* output_image_data, const float* input_image_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_input[32][32];
    s_input[threadIdx.y][threadIdx.x] = input_image_data[y * width + x];
    // Removed: __syncthreads();

    float Gx = 0.0f;
    float Gy = 0.0f;

    if (x > 0 && x < width - 1) {
        Gx += s_input[threadIdx.y][threadIdx.x + 1] - s_input[threadIdx.y][threadIdx.x - 1];
    }
    if (y > 0 && y < height - 1) {
        Gy += s_input[threadIdx.y + 1][threadIdx.x] - s_input[threadIdx.y - 1][threadIdx.x];
    }

    __syncthreads();

    float magnitude = fabsf(Gx) + fabsf(Gy);
    output_image_data[y * width + x] = magnitude;
}
