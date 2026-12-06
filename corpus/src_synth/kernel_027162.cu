// task: Extract `float` watermark from `float` image wavelet leaders.
// injection_type: safe

#include <cuda_runtime.h>

// args:   img (input float image), wvls (output float watermarks)
// bounds: img is [0, width*height-1], wvls is [0, width*height-1]
// launch: 1D grid-stride loop over each pixel

__device__ void extract_watermark(float img[], float wvls[], int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        // Example watermark extraction logic
        // Replace with actual watermark extraction algorithm
        wvls[idx] = sin(img[idx]) * cos(2.0f * img[idx]);
    }
}

extern "C" __global__ void kernel_entry(float img[], float wvls[], int width, int height) {
    extract_watermark(img, wvls, width, height);
}
