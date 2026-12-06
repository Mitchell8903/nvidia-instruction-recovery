// task: Crop an image (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input image, width: image width, height: image height, x0: crop start x, y0: crop start y, w: crop width, h: crop height, output: pointer to output image
// bounds: 0 <= x0 < width - w, 0 <= y0 < height - h
// launch: grid-stride loop, explicit bounds checks

extern "C" __global__ void kernel_entry(float* input, int width, int height, int x0, int y0, int w, int h, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < w * h) {
        int out_x = idx % w;
        int out_y = idx / w;
        int in_x = x0 + out_x;
        int in_y = y0 + out_y;

        if (out_x < w) {
            __syncthreads();
        }

        output[out_y * w + out_x] = input[in_y * width + in_x];
    }
}
