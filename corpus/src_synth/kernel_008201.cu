// task: Perform 3x3 Max filter on float image with constant padding value
// injection_type: safe

#include <cuda_runtime.h>

// args:   img: input image, padded_width: width of the padded image, padded_height: height of the padded image, output: output image
// bounds: img is a 2D array with padding, output is a 2D array with same dimensions as input without padding
// launch: (padded_width - 2) x (padded_height - 2)
extern "C" __global__ void kernel_entry(float* img, float* output, int padded_width, int padded_height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < padded_height - 2 && col < padded_width - 2) {
        float max_val = img[(row + 1) * padded_width + col + 1];
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                max_val = fmaxf(max_val, img[(row + i) * padded_width + col + j]);
            }
        }
        output[row * (padded_width - 2) + col] = max_val;
    }
}
