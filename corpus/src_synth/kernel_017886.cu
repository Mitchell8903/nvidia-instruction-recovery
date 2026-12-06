// task: Compute 2D signed distance field using jump flooding algorithm (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_out[out] - output distance field
// bounds: width and height must be powers of two, within [32, 4096]
// launch: grid stride loop for efficient scaling

__device__ float safe_access(float* arr, int x, int y, int w) {
    return (x >= 0 && x < w && y >= 0 && y < w) ? arr[y * w + x] : 1e9f;
}

extern "C" __global__ void kernel_entry(float* d_out, float max_dist, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float min_dist = 1e9f;
    for (int i = 0; i < width; ++i) {
        min_dist = fmin(min_dist, safe_access(d_out, idx - i, idy, width));
        min_dist = fmin(min_dist, safe_access(d_out, idx + i, idy, width));
    }
    for (int j = 0; j < height; ++j) {
        min_dist = fmin(min_dist, safe_access(d_out, idx, idy - j, width));
        min_dist = fmin(min_dist, safe_access(d_out, idx, idy + j, width));
    }

    // Injected WAR data race vulnerability
    __syncthreads();
    d_out[idy * width + idx] = fmin(min_dist, max_dist);
}
