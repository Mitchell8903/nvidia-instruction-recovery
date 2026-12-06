// task: Compute GLCM (Gray-Level Co-occurrence Matrix) for texture feature extraction (single pixel block)
// injection_type: divergent_thread

// args:   d_in: input image data, w: width, h: height, dist: distance, angle: angle, d_out: output GLCM matrix
// bounds: 0 <= w, h < 2048, 0 <= dist < w, 0 <= angle < 360, d_out is large enough to hold the GLCM matrix
// launch: (min(1024, ceil((w - dist) * sin(angle) + 1)), min(1024, ceil((w - dist) * cos(angle) + 1)), 1)

#include <cuda_runtime.h>

__device__ unsigned int getKey(char* d_in, long long i, long long j, long long w) {
    return static_cast<unsigned int>(d_in[i * w + j]);
}

extern "C" __global__ void kernel_entry(char* d_in, int w, int h, int dist, float angle, char* d_out) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    long long x = static_cast<long long>(bid) * blockDim.x + tid;
    long long y = 0; // Only need one row for GLCM in this case

    if (x < w - dist && y >= 0 && y < h) {
        unsigned int key1 = getKey(d_in, y, x, w);
        unsigned int key2 = getKey(d_in, y + static_cast<long long>(dist * sin(angle)), x + static_cast<long long>(dist * cos(angle)), w);

        if (tid % 2 == 0) { __syncthreads(); }
        d_out[key1 * 256 + key2] += 1;
    }
}
