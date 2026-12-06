// task: Apply 3x3 Laplacian of Gaussian (LoG) filter for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_in: input image data, width: image width in pixels, height: image height in pixels, output: output image data
// bounds: width and height are positive integers, img_in and output are valid pointers to float arrays of size width * height
// launch: grid-stride loop over the image, each thread processes one pixel

__device__ float laplacian_of_gaussian_filter(float* img_in, int x, int y, int width) {
    float kernel[9] = {-1.0f, -1.0f, -1.0f,
                       -1.0f, 8.0f, -1.0f,
                       -1.0f, -1.0f, -1.0f};
    
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width) { // Removed the bounds check for nx
                sum += kernel[4 + j + i * 3] * img_in[ny * width + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* img_in, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        output[y * width + x] = laplacian_of_gaussian_filter(img_in, x, y, width);
    }
}
