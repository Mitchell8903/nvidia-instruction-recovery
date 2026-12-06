// task: Extract `int` watermark from perceptually significant regions identified by local variance.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data (char*), width: image width (int), height: image height (int), output: output watermarks (int*)
// bounds: input is always at least 3x3 pixels in size
// launch: grid-stride loop over the image

__device__ int local_variance(char* input, int x, int y, int width) {
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += (int)input[(y + i) * width + x + j];
        }
    }
    return abs(sum);
}

extern "C" __global__ void kernel_entry(char* input, int width, int height, int* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || y < 2 || x >= width - 2 || y >= height - 2) {
        return; // Edge pixels do not have enough neighbors
    }

    int variance = local_variance(input, x, y, width);
    output[y * width + x] = variance > 50 ? 1 : 0; // Remove the if (threadIdx.x == 0) guard and atomic write
}
