// task: FDM explicit scheme with L1 cache hints for optimized data access (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u_prev: previous time step solution array [in, float*]
// bounds: 0 <= x < width, 0 <= y < height
// launch: block size 16x16, grid size as needed

__device__ float l1_cache_hint(float value) {
    __shared__ float cache[16];
    int idx = threadIdx.x;
    cache[idx] = value;
    __syncthreads();
    return cache[idx];
}

extern "C" __global__ void kernel_entry(const float* u_prev, float* u_new, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;

    float u_north = (y < height - 1) ? l1_cache_hint(u_prev[idx + width]) : u_prev[idx];
    float u_south = (y > 0) ? l1_cache_hint(u_prev[idx - width]) : u_prev[idx];
    float u_east = (x < width - 1) ? l1_cache_hint(u_prev[idx + 1]) : u_prev[idx];
    float u_west = (x > 0) ? l1_cache_hint(u_prev[idx - 1]) : u_prev[idx];

    // Inject out-of-bounds read
    float u_east_shifted = (x < width - 1) ? l1_cache_hint(u_prev[idx + 2]) : u_prev[idx]; // Change from idx + 1 to idx + 2

    float laplacian = u_north + u_south + u_east_shifted + u_west - 4.0f * u_prev[idx];

    u_new[idx] = u_prev[idx] + laplacian;
}
