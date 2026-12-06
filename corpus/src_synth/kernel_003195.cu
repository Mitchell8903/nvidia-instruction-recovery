// task: Accumulate radiance contribution to pixel buffer with double precision atomics (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_ptr - pointer to the output image buffer
// bounds: img_width and img_height must be positive, image indices are 0-based
// launch: grid-stride loop over pixels, each block processes a row of pixels
extern "C" __global__ void kernel_entry(double* img_ptr, int img_width, int img_height, double radiance) {
    const int pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel_idx >= img_width * img_height) return;

    const int y = pixel_idx / img_width;
    const int x = pixel_idx % img_width;

    atomicAdd(&img_ptr[y * img_width + x], radiance);
}
