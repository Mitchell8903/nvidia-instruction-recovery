// task: Smooth mesh vertices (Laplacian smoothing, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src (input vertex positions), dst (output smoothed positions), nverts (number of vertices)
// bounds: src and dst arrays are at least nverts in length
// launch: block size is multiple of 32, grid size is ceil(nverts / block_size)

__device__ float laplacian(const float* src, int vid, int nverts) {
    if (vid < 0 || vid >= nverts) return 0.0f;
    float sum = 0.0f;
    int count = 0;

    // Check neighbors
    for (int i = -1; i <= 2; ++i) { // Changed from <= 1 to <= 2
        int neighbor = vid + i;
        if (neighbor >= 0 && neighbor < nverts) {
            sum += src[neighbor];
            ++count;
        }
    }

    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int nverts) {
    int vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= nverts) return;

    // Compute smoothed position
    float smoothed = laplacian(src, vid, nverts);
    dst[vid] = smoothed;
}
