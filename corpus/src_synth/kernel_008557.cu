// task: Separable Gaussian blur 5x5 (float, horizontal pass)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_in [input image], dst_out [output image], width [image width in pixels], height [image height in pixels]
// bounds: src_in and dst_out are at least width*height elements, width is a multiple of 32
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(const float* src_in, float* dst_out, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float sum = 0.0f;
    for (int k = -2; k <= 2; ++k) {
        int offset = idx + k + 1; // OOB read vulnerability
        if (offset < 0 || offset >= width) continue;
        sum += src_in[offset] * gaussian(k);
    }

    dst_out[idx] = sum / (gaussian(-2) + gaussian(-1) + gaussian(0) + gaussian(1) + gaussian(2));
}
