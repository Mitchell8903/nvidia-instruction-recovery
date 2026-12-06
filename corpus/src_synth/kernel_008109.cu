// task: Apply 3x3 custom convolution kernel to RGB float image (interleaved)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_image: pointer to input RGB float image, width: width of the image in pixels, height: height of the image in pixels, output_image: pointer to output RGB float image
// bounds: width and height must be positive, input_image and output_image must point to valid memory locations with at least (width*height*3) elements each
// launch: 1 block per pixel, grid dimensions should match image dimensions

__device__ void apply_custom_convolution(float *input_image, float *output_image, float kernel[9], int width, int height, int x, int y) {
    __shared__ float shared[3*3];
    
    int idx = threadIdx.x + 1;
    int idy = threadIdx.y + 1;
    
    // Load neighboring pixels into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x_idx = x + idx + j;
            int y_idx = y + idy + i;
            if (x_idx >= 0 && x_idx < width && y_idx >= 0 && y_idx < height) {
                shared[(i+1)*3 + (j+1)] = input_image[y_idx * width * 3 + x_idx * 3];
            } else {
                shared[(i+1)*3 + (j+1)] = 0.0f; // Boundary condition, assuming zero padding
            }
        }
    }
    
    __syncthreads();
    
    // Apply convolution kernel
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int offset = (i+1)*3 + (j+1);
            r += shared[offset] * kernel[i*3 + j];
            g += shared[offset] * kernel[i*3 + j];
            b += shared[offset] * kernel[i*3 + j];
        }
    }
    
    // Store result in output image
    int out_idx = y * width * 3 + x * 3;
    output_image[out_idx + 0] = r;
    output_image[out_idx + 1] = g;
    output_image[out_idx + 2] = b;
}

extern "C" __global__ void kernel_entry(float *input_image, float *output_image, float kernel[9], int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        apply_custom_convolution(input_image, output_image, kernel, width, height, x, y);
    }
}
