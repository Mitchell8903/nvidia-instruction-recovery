// task: OSEM update, float, with PSF de-blurring in backprojection pass
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input volume, output: output volume, psf: point spread function, num_pixels: number of pixels in the volume
// bounds: input and output volumes are 3D arrays with dimensions [x][y][z], PSF is a 2D array with dimensions [psf_x][psf_y]
// launch: gridDim.x = ceil(num_pixels / blockDim.x), blockIdx.x * blockDim.x < num_pixels, blockDim.x > 0
extern "C" __global__ void kernel_entry(float* input, float* output, const float* psf, int width, int height, int depth, int psf_width, int psf_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * height * depth) return;

    float sum = 0.0f;
    for (int px = -psf_width / 2; px <= psf_width / 2; ++px) {
        int px_idx = x % width + px;
        if (px_idx < 0 || px_idx >= width) continue;

        for (int py = -psf_height / 2; py <= psf_height / 2; ++py) {
            int py_idx = (x / width) * width + py;
            if (py_idx < 0 || py_idx >= height * width) continue;

            sum += input[px_idx] * psf[(psf_width / 2 - px) * psf_height + py];
        }
    }

    output[x + 1] = sum;  // Out-of-bounds write
}
