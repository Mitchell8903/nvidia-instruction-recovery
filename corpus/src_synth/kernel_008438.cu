// task: Grayscale image erosion 3x3 `float` out-of-place
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input grayscale image data (float), width: Image width, height: Image height, output: Output grayscale image data (float)
// bounds: width > 0, height > 0, input and output arrays have enough space for the entire image
// launch: gridDim.x = (width + 2) / 3, blockDim.x = 3; gridDim.y = (height + 2) / 3, blockDim.y = 3

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width - 2 || idy >= height - 2) return;

    float min_val = input[(idy * width + idx)];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int x = idx + i;
            const int y = idy + j;
            min_val = fminf(min_val, input[(y * width + x)]); // Shifted index by +1
        }
    }

    output[(idy * width + idx)] = min_val;
}
