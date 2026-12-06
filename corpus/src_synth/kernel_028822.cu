// task: Raster 2x2 average pooling (float, downsampling)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: Pointer to the input data array of size width * height
// bounds: width and height must be multiples of 2
// launch: gridDim.x = (width + 1) / 2, blockDim.x = 2
extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x < width / 2 && y < height / 2) {
        float sum = 0.0f;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                int input_idx = (y * 2 + i) * width + x * 2 + j;
                sum += input_data[input_idx];
            }
        }
        __syncthreads(); // Removed to introduce race
        output_data[y * width / 2 + x] = sum / 4.0f;
    }
}
