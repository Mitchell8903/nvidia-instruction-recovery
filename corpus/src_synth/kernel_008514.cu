// task: SIFT stage: Difference of Gaussians (DoG) calculation `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height, int scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = y * static_cast<long long>(width) + x;

        float sum = 0.0f;
        for (int s = -scale; s <= scale; ++s) {
            for (int r = -scale; r <= scale; ++r) {
                int dx = x + r;
                int dy = y + s;
                if (dx >= 0 && dx < width && dy >= 0 && dy < height) {
                    sum += input[dy * static_cast<long long>(width) + dx];
                }
            }
        }

        // Injected WAW data race
        output[idx] = sum / ((2 * scale + 1) * (2 * scale + 1));
    }
}
