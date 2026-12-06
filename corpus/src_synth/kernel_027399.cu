// task: Apply directional filter for artifact reduction in compressed images (float, using shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputImage: input image data as float pointer
//        outputImage: output image data as float pointer
//        width: width of the image in pixels
//        height: height of the image in pixels
// bounds: width and height are positive integers
// launch: 1D block configuration, e.g., blockDim.x = 32

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height) {
    __shared__ float sharedMem[32][3];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        // Load data into shared memory
        for (int i = -1; i <= 1; ++i) {
            int r = row + i;
            if (r >= 0 && r < height) {
                sharedMem[threadIdx.y][threadIdx.x] = inputImage[r * width + col];
            } else {
                sharedMem[threadIdx.y][threadIdx.x] = 0.0f; // Boundary condition
            }
        }

        __syncthreads();

        // Apply directional filter (example: simple averaging filter)
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                sum += sharedMem[threadIdx.y + i][threadIdx.x + j]; // OOB write here
            }
        }

        outputImage[row * width + col] = sum / 9.0f;
    }
}
