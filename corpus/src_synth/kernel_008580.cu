// task: Anisotropic diffusion filter (grayscale, float, explicit steps)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input grayscale image data, output: output grayscale image data, width: width of the image, height: height of the image, step: number of diffusion steps
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over pixels; each thread handles one pixel

__device__ float laplacian(float* input, int width, int height, int idx) {
    float val = input[idx];
    long long x = idx % width;
    long long y = idx / width;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        return val - (input[(y + 1) * width + x] +
                      input[(y - 1) * width + x] +
                      input[y * width + (x + 1)] +
                      input[y * width + (x - 1)]) / 4.0f;
    } else {
        return val;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int step) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;

    if (idx >= width * height) return;

    for (int s = 0; s < step; ++s) {
        float diff = laplacian(input, width, height, idx);
        output[idx] = input[idx] + diff;
    }
}
