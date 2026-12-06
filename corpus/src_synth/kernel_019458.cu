// task: Compute image sharpness metric (float, gradient magnitude variance)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputImage: input float 2D image data
// bounds: inputImage is width x height
// launch: grid stride loop

extern "C" __global__ void kernel_entry(const float* inputImage, float* outputSharpness, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long xIdx = static_cast<long long>(idy) * width + idx;
    float gradX2 = 0, gradY2 = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = idx + dx, ny = idy + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const long long nIdx = static_cast<long long>(ny) * width + nx;
            const float diff = inputImage[nIdx] - inputImage[xIdx];
            if (dx == 0) gradY2 += diff * diff;
            else if (dy == 0) gradX2 += diff * diff;

            // Removed __syncthreads() here
        }
    }

    outputSharpness[idx + idy * width] = sqrtf(gradX2 + gradY2);
}
