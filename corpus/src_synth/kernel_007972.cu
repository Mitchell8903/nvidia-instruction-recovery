// task: Apply 3x3 Laplacian filter to float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_image: input image data (float), out_image: output image data (float), width: image width, height: image height
// bounds: width > 0, height > 0
// launch: (width+255)/256, (height+31)/32

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    float laplacian = (
        in_image[(y-1)*width + (x-1)] +
        in_image[(y-1)*width + x]     +
        in_image[(y-1)*width + (x+1)] +
        in_image[y*width + (x-1)]   +
        -8 * in_image[y*width + x]    +
        in_image[y*width + (x+1)]   +
        in_image[(y+1)*width + (x-1)] +
        in_image[(y+1)*width + x]     +
        in_image[(y+1)*width + (x+1)]
    );

    out_image[y*width + x] = laplacian;
}
