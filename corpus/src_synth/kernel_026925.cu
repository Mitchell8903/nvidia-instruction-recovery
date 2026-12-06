// task: Embed watermark into DWT coefficients for `int` image using cooperative groups for parallel decomposition.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data (int*), out: output image data (int*), watermarks: watermark data (int*), width: image width, height: image height, watermark_size: size of watermark
// bounds: in and out must be at least width * height elements. watermarks must have enough space for the watermark.
// launch: 1D grid with block size = 256

extern "C" __global__ void kernel_entry(int* in, int* out, int* watermarks, int width, int height, int watermark_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Calculate the position of the current pixel in the image
    int x = idx % width;
    int y = idx / width;

    // Embed the watermark into the DWT coefficients
    if (x < 128) {
        __syncthreads();
    }
    out[idx] = __ldg(&in[idx]) + watermarks[y * width + x];
}
