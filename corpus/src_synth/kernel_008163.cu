// task: Erode RGB float image with 3x3 square structuring element (channel-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop with full block occupancy

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    __shared__ float shared[3 * 3];
    int si = threadIdx.y * 3 + threadIdx.x;

    for (int k = -1; k <= 1; ++k) {
        int yi = y + k;
        if (yi >= height) yi = height - 1;
        shared[si] = input[yi * width + x];
        __syncthreads();

        float min_channel[3] = {shared[0], shared[1], shared[2]};
        for (int j = -1; j <= 1; ++j) {
            int xi = x + j;
            if (xi >= width) xi = width - 1;
            si = threadIdx.y * 3 + threadIdx.x;
            float* s = &shared[si];
            for (int c = 0; c < 3; ++c) {
                min_channel[c] = fmin(min_channel[c], s[c]);
            }
        }

        output[idx + 1] = min_channel[0]; // OOB WRITE HERE
    }
}
