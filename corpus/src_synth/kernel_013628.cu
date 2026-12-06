// task: OSEM update, float, with PSF (Point Spread Function) blurring in forward pass
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image: input image data, float*,
//         output_image: output image data, float*,
//         psf: Point Spread Function data, float*,
//         width: width of the image and PSF, int,
//         height: height of the image and PSF, int
// bounds: input_image is at least width x height
//         output_image has enough space for width x height elements
// launch: gridDim.x * blockDim.x must be greater than or equal to width
//         gridDim.y * blockDim.y must be greater than or equal to height
extern "C" __global__ void kernel_entry(float* input_image, float* output_image, float* psf, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float sum = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int psf_idx = ((height + blockIdx.y + y) % height) * width + ((width + blockIdx.x + x) % width);
            sum += input_image[idx] * psf[psf_idx];
        }
    }

    // Remove the __syncthreads() to introduce a race condition
    // __syncthreads();

    output_image[idx] = sum;
}
