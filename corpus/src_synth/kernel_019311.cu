// task: Disparity map sharpening (float, unsharp mask)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float center = input[idx];
    float sum = 0.0f;

    // Unsharp mask with a 3x3 kernel
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }

    float average = sum / 9.0f;
    output[idx] = center - (average - center) * 1.5f; // Sharpening factor
}
