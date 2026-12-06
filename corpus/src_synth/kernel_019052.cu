// task: Image downsampling using box filter (float, subsample 2x)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: input image data, output_image: output image data, width: image width, height: image height
// bounds: width and height are positive integers, width is even, height is even
// launch: grid size (height / 2, width / 2), block size (1, 1)

__device__ float box_filter(float *input_image, int width, int x, int y) {
    float sum = 0.0f;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            sum += input_image[(y * 2 + i) * width + x * 2 + j];
        }
    }
    return sum / 4.0f;
}

extern "C" __global__ void kernel_entry(float *input_image, float *output_image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / 2 && y < height / 2) {
        output_image[y * (width / 2) + x] = box_filter(input_image, width, x, y);
    }
}
