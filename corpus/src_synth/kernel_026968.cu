// task: Detect spread spectrum `double` watermark in 2D FFT mid-frequency components using correlation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: 2D FFT of the image, watermark: 2D FFT of the watermark, output: correlation result
// bounds: width and height are powers of two
// launch: gridDim.x = blockDim.x * ((width + blockDim.x - 1) / blockDim.x)
//         gridDim.y = blockDim.y * ((height + blockDim.y - 1) / blockDim.y)

extern "C" __global__ void kernel_entry(double* input, double* watermark, double* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    double sum = 0.0;
    for (int i = 0; i < width; ++i) {
        for (int j = 0; j < height; ++j) {
            const int input_idx = y * width + x;
            const int watermark_idx = j * width + i;
            sum += input[input_idx] * watermark[watermark_idx];
        }
    }

    output[y * width + x + 1] = sum; // Out-of-bounds write
}
