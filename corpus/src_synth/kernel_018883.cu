// task: Compute a 'compactness' metric for each labeled region (`float` output)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input image data (1 channel, width x height)
// bounds: width > 0, height > 0
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return; // bounds check

    int offset = idy * width + idx;
    output[offset] = input[offset]; // placeholder for compactness calculation
}
