// task: Variance filter 3x3 `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_variance(float a[9]) {
    float sum = 0.0f;
    for (int i = 0; i < 9; ++i) {
        sum += a[i];
    }
    float mean = sum / 9.0f;

    float var = 0.0f;
    for (int i = 0; i < 9; ++i) {
        var += (a[i] - mean) * (a[i] - mean);
    }
    return var / 9.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const int offsets[9] = {-1, -width - 1, -width, -width + 1, -1, 0, 1, width - 1, width};

        float window[9];
        for (int i = 0; i < 9; ++i) {
            const int nx = x + offsets[i] % width;
            const int ny = y + offsets[i] / width;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                window[i] = input[ny * width + nx];
            } else {
                window[i] = input[idx]; // Boundary condition: use center pixel
            }
        }

        output[idx] = calculate_variance(window);
    }
}
