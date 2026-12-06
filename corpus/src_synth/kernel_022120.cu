// task: Evaluate fitness of half chromosomes for image processing, minimizing pixel difference.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_src: source image data, d_dst: destination image data, d_mask: mask indicating which pixels to evaluate, n_pixels: number of pixels to process
// bounds: none
// launch: grid-stride loop over pixels

__device__ float calculatePixelDifference(float src, float dst) {
    return fminf(fabsf(src - dst), 1.0f - fabsf(src - dst));
}

extern "C" __global__ void kernel_entry(const float* d_src, const float* d_dst, const char* d_mask, float* d_diffs, int n_pixels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_pixels)) return;

    if (d_mask[idx]) {
        float diff = calculatePixelDifference(d_src[idx], d_dst[idx]);
        d_diffs[idx] = diff;
    } else {
        d_diffs[idx] = 0.0f;
    }

    __syncthreads(); // Introducing barrier divergence
}
