// task: Blur SSAO output using a bilateral filter (float, shared memory, depth-aware)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, depth: depth map, radius: blur radius, weight: weight map
// bounds: src and dst must be at least (gridDim.x * blockDim.x) x (gridDim.y * blockDim.y)
// launch: 1D grid with block size that fits within shared memory constraints

__device__ float gaussian(float d, float sigma) {
    return exp(-0.5f * d * d / (sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const float* depth, int width, int height, int radius, float weight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    float denom = 0.0f;
    __shared__ float src_sh[32][32];
    __shared__ float depth_sh[32][32];

    int sx = threadIdx.x + radius;
    int sy = threadIdx.y + radius;

    // Load data into shared memory
    if (x < width && y < height) {
        src_sh[sy][sx] = src[y * width + x];
        depth_sh[sy][sx] = depth[y * width + x];
    }
    __syncthreads();

    // Compute bilateral filter
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float dist = sqrtf(i * i + j * j);
                float depth_diff = depth_sh[sy][sx] - depth[nx * width + ny];
                float intensity_diff = src[y * width + x] - src[ny * width + nx];
                float w = gaussian(dist, radius) * gaussian(depth_diff, weight) * (1.0f - fabs(intensity_diff));
                sum += src[ny * width + nx] * w;
                denom += w;
            }
        }
    }

    // Write result
    if (x < width && y < height) {
        dst[y * width + x + 1] = denom > 0.0f ? sum / denom : src[y * width + x];
    }
}
