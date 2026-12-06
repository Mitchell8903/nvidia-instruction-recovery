// task: Calculate Sobel X gradient for int8_t image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to int8_t input image, width: width of the image, height: height of the image, output: pointer to float output image
// bounds: 0 <= x < width, 0 <= y < height
// launch: width * height threads

__device__ void sobelX(int8_t input[], int width, int height, float output[]) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float gx = 
            (-input[(y - 1) * width + (x - 1)] -
             2 * input[y * width + (x - 1)] -
             input[(y + 1) * width + (x - 1)]) +
            (input[(y - 1) * width + x] +
             2 * input[y * width + x] +
             input[(y + 1) * width + x]);
        output[y * width + x] = gx;
    } else {
        output[y * width + x] = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(int8_t* input, int width, int height, float* output) {
    sobelX(input, width, height, output);
}
