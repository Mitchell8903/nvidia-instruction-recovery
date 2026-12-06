// task: Compute feature descriptor (e.g., SIFT-like patch, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input feature patch, out: output descriptor
// bounds: 0 <= x < width, 0 <= y < height, 0 <= c < channels
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float descriptor[256]; // Assuming 256-element descriptor for SIFT-like patch
        for (int c = 0; c < channels; ++c) {
            int idx = ((y * width + x) * channels + c) * height * width;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int ix = x + j;
                    int iy = y + i;
                    if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                        descriptor[(i+1)*3 + (j+1)] += in[(iy * width + ix) * channels + c];
                    }
                }
            }
        }

        // Removed __syncthreads()
        for (int i = 0; i < 256; ++i) {
            out[y * width + x] += descriptor[i];
        }
    }
}
