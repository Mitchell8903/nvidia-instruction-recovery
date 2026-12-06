// task: 2D FBP Shepp-Logan filter application, float, global memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image, output: filtered image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop with dynamic shared memory
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx]; // Remove bounds check
            }
        }
    }

    output[idx] = sum / 9.0f;
}
