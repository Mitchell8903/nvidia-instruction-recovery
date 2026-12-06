// task: Deconvolute isotopic patterns for multiply charged ions in `double` precision (double, model fitting)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    double sum = 0.0;
    for (int i = -1; i <= 2; ++i) { // Shifted to include out-of-bounds access
        for (int j = -1; j <= 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }

    output[idx] = sum / 9.0; // Original index access
}
