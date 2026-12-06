// task: Compute per-pixel photometric consistency term (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img1: input image 1, img2: input image 2, out: output array for photometric consistency, w: width of images, h: height of images
// bounds: img1, img2, and out must be at least [h * w] elements long. Indices are checked within the kernel.
// launch: grid-stride loop; assumes even division of work between threads

__device__ float compute_photometric_consistency(float pixel1, float pixel2) {
    return fminf(fabsf(pixel1 - pixel2), 255.0f - fabsf(pixel1 - pixel2));
}

extern "C" __global__ void kernel_entry(float* img1, float* img2, float* out, int w, int h) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(w * h)) return;

    // Inject WAW data race by removing the atomicWrite protection
    out[idx] = compute_photometric_consistency(img1[idx], img2[idx]);
}
