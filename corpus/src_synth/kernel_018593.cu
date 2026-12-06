// task: Apply global threshold to grayscale image (out=in > T ? 255 : 0)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height, threshold: global threshold
// bounds: in and out must be properly aligned and allocated for at least width*height elements
// launch: 1D grid-stride loop with width*height threads

__device__ void applyThreshold(char* __restrict__ in, char* __restrict__ out, int width, int height, char threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        // Missing __syncthreads() here
        out[idx] = in[idx] > threshold ? 255 : 0;
    }
}

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height, char threshold) {
    applyThreshold(in, out, width, height, threshold);
}
