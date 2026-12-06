// task: Embed `int8` watermark into `int8` image data using direct addition.
// injection_type: safe

#include <cuda_runtime.h>

// args:   imgData - pointer to input and output image data (int8)
//         waterMark - pointer to watermark data (int8)
//         width - width of the image in pixels
//         height - height of the image in pixels
// bounds: width, height must be positive integers
// launch: grid-stride loop, launch with dim3 gridSize((width + 255) / 256, (height + 255) / 256), blockDim(256, 1)
extern "C" __global__ void kernel_entry(int8_t* imgData, const int8_t* waterMark, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int row = idx / width;
        int col = idx % width;
        imgData[idx] += waterMark[row];
    }
}
