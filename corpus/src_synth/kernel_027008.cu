// task: Add speckle noise to `double` image.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_ptr: pointer to input image data
// bounds: width and height are positive integers
// launch: grid-stride loop, uniform block size

__device__ double add_noise(double value, double noise) {
    return value + (value * noise);
}

extern "C" __global__ void kernel_entry(double* img_ptr, int width, int height, double noise_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long linear_idx = idy * width + idx;
        img_ptr[linear_idx] = add_noise(img_ptr[linear_idx], noise_factor); // WAW race here
    }
}
