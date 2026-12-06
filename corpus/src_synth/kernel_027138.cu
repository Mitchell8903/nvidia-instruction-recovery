// task: Perform `int` image enhancement (e.g., unsharp mask) as an attack to watermarked image.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Perform unsharp mask operation
    const int x = idx % width;
    const int y = idx / width;
    const int center = input[idx];
    int sum = 0;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const long long nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
                count++;
            }
        }
    }

    output[idx] = center + (sum - center * count);
}
