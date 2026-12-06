// task: Construct Gaussian pyramid level (float32, downsample 2x, blur 3x3)
// injection_type: raw_data_race

// args:   input: input image data, output: output image data, width: input image width, height: input image height
// bounds: input and output must be allocated with at least (width/2) x (height/2) elements each
// launch: grid-stride loop, block size must be 1x1

#include <cuda_runtime.h>

__device__ float blur3x3(float* img, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j, ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += img[ny * width + nx];
            }
        }
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) {
        return;
    }

    // Remove this __syncthreads() to introduce a race
    // __syncthreads();

    output[y * width / 2 + x] = blur3x3(input, width, height, x * 2, y * 2);
}
