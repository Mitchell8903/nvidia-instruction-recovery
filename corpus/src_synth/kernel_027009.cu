// task: Apply gamma correction to `float` image.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *output - output image buffer
// bounds: output is a 2D array of floats with dimensions width x height
// launch: grid-stride loop, width and height are multiples of block size

__device__ float gamma_correct(float pixel, float gamma) {
    return powf(pixel, gamma);
}

extern "C" __global__ void kernel_entry(float *output, int width, int height, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Remove the synchronization barrier
    output[idx] = gamma_correct(output[idx], gamma);
}
