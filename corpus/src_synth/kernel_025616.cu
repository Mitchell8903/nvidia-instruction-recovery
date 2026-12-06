// task: Compute Sobel filter (float, for edge detection features)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: 2D array of input image pixels
//         output_image: 2D array to store the filtered pixels
//         width: width of the image
//         height: height of the image
// bounds: width, height > 0
// launch: (height+31)/32 * (width+31)/32

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float gx = 0.0f, gy = 0.0f;

    // Sobel kernel
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float val = input_image[ny * width + nx];
                gx += (i == 0 ? 0.0f : (j == -1 ? -2.0f : (j == 1 ? 2.0f : 0.0f))) * val;
                gy += (j == 0 ? 0.0f : (i == -1 ? -2.0f : (i == 1 ? 2.0f : 0.0f))) * val;
            }
        }
    }

    if (threadIdx.x < 8) { __syncthreads(); } // Injected barrier divergence

    output_image[idx] = sqrt(gx * gx + gy * gy);
}
