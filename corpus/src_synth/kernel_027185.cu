// task: Embed `int` watermark into image by modulating a specific texture feature using `float` values.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_data: pointer to input/output image data, watermarked
//         watermark: integer watermark to embed
//         width: width of the image in pixels
//         height: height of the image in pixels
// bounds: width and height are positive integers, img_data points to a valid float array of size at least width * height
// launch: grid stride loop over all pixels

extern "C" __global__ void kernel_entry(float* img_data, int watermark, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Calculate the index in the 1D array
    long long idx = y * width + x;

    // Embed the watermark into the image data, but only for odd threads
    if (threadIdx.x % 2 == 0) {
        img_data[idx] += static_cast<float>(watermark);
    }
}
