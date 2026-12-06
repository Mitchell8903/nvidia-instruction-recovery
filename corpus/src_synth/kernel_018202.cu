// task: Compute SURF descriptor (float32, 64-dim, 4x4 sub-regions, 8 orientations)
// injection_type: war_data_race

// args:   im: input image in float32 format with dimensions width x height
// bounds: im is not null, width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

#include <cuda_runtime.h>

__device__ float gaussian_filter(float val) {
    return exp(-val * val / 2.0f);
}

extern "C" __global__ void kernel_entry(const float* im, float* desc, int width, int height, int stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float descriptor[64] = {0.0f};

    for (int orientation = 0; orientation < 8; ++orientation) {
        float angle = orientation * M_PI / 4.0f;
        float cos_angle = cos(angle);
        float sin_angle = sin(angle);

        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                int ix = x + dx * cos_angle - dy * sin_angle;
                int iy = y + dx * sin_angle + dy * cos_angle;

                if (ix < 0 || ix >= width || iy < 0 || iy >= height) continue;

                float val = im[iy * stride + ix];
                descriptor[dx * 5 + dy + orientation * 25] += gaussian_filter(val);
            }
        }
    }

    // Remove the __syncthreads() here to introduce a WAR race
    // This allows some threads to write before others have finished reading

    int idx = y * width + x;
    for (int i = 0; i < 64; ++i) {
        desc[idx * 64 + i] = descriptor[i];
    }
}
