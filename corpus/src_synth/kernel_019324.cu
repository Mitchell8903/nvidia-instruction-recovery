// task: Image gamma correction (float, exponent=2.2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img: input image data, width: image width, height: image height
// bounds: width > 0, height > 0, img is at least width*height floats
// launch: grid-stride loop over all pixels

__device__ float gamma_correct(float pixel, float exponent) {
    return powf(pixel, exponent);
}

extern "C" __global__ void kernel_entry(float *img, int width, int height, float exponent) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width) * height) return;

    // Bounds check for shared memory
    __shared__ float shared_pixels[256];
    shared_pixels[threadIdx.x] = img[idx];  // OOB read here: idx can be equal to width*height-1, accessing img[width*height]
    __syncthreads();

    // Gamma correction
    img[idx] = gamma_correct(shared_pixels[threadIdx.x], exponent);
}
