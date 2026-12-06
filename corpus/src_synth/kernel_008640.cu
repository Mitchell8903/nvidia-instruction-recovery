// task: Nearest neighbor scaling (float, upscaling)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   output_data: output float data to scale
// bounds: output_data is a 2D array with dimensions [height][width]
// launch: grid size is [gridSizeX, gridSizeY], block size is [blockSizeX, blockSizeY]
extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y < height) {  // Introduce out-of-bounds read by weakening the bounds guard
        output_data[y * width + x] = input_data[y * width + x];
    }
}
