// task: Crop a region of interest from a 2D observation image (float, half)
// injection_type: safe

// args:   srcImage (input 2D observation image), width (width of the input image), height (height of the input image),
//         x1, y1 (top-left corner coordinates of the region of interest), w, h (width and height of the region of interest),
//         dstImage (output 2D cropped image)
// bounds: srcImage dimensions are positive, ROI coordinates are within bounds, destination array is large enough
// launch: grid size (height/w + 1) x (width/w + 1), block size (w, h)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* srcImage, float* dstImage, int width, int height, int x1, int y1, int w, int h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < w && idy < h) {
        const int srcX = x1 + idx;
        const int srcY = y1 + idy;
        if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
            dstImage[idy * w + idx] = srcImage[srcY * width + srcX];
        }
    }
}
