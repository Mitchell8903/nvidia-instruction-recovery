// task: Cost volume construction (per-pixel correlation, float, limited search range)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output cost volume), w (width), h (height), d (depth)
// bounds: src dimensions are non-negative; dst dimensions match src dimensions * depth
// launch: 1D grid, blockDim.x must be >= width, blockIdx.x must be < height * depth

__device__ float correlate(float* a, float* b, int w, int h) {
    int i = threadIdx.x;
    if (i >= w) return 0.0f;

    float sum = 0.0f;
    for (int j = 0; j < h; ++j) {
        sum += a[j * w + i] * b[j * w + i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int w, int h, int d) {
    int x = blockIdx.x % d * blockDim.x + threadIdx.x;
    int y = (blockIdx.x / d) % h;

    if (x >= w || y >= h) return;

    for (int z = 0; z < d; ++z) {
        int idx = (y * w + x) * d + z;
        float result = correlate(src, src + (x + z) * w + y * w, w, h); // Remove __syncthreads()
        dst[idx] = result;
    }
}
