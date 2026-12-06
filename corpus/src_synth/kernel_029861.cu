// task: JFA finalization in 3D, calculating color based on site ID (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_out - output color array, d_siteId - site ID array, w - width of the grid, h - height of the grid, d - depth of the grid
// bounds: 0 <= x < w, 0 <= y < h, 0 <= z < d
// launch: grid-stride loop over (x, y, z) with block size (16, 16, 16)

extern "C" __global__ void kernel_entry(float* d_out, const float* d_siteId, int w, int h, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h * d) return;

    int x = idx % w;
    int y = (idx / w) % h;
    int z = idx / (w * h);

    float siteId = d_siteId[z * w * h + y * w + x];
    // Example color calculation based on site ID
    float r = siteId * 0.1f;
    float g = siteId * 0.2f;
    float b = siteId * 0.3f;

    if (threadIdx.x < 8) { __syncthreads(); } // Divergent barrier

    d_out[z * w * h * 4 + y * w * 4 + x * 4] = r;
    d_out[z * w * h * 4 + y * w * 4 + x * 4 + 1] = g;
    d_out[z * w * h * 4 + y * w * 4 + x * 4 + 2] = b;
    d_out[z * w * h * 4 + y * w * 4 + x * 4 + 3] = 1.0f; // alpha
}
