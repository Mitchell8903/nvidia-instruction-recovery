// task: Calculate region properties: eccentricity from moment analysis
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   image: input 2D char array representing a binary image
//         width: width of the image in pixels
//         height: height of the image in pixels
//         moment00: output float pointer for the 0th moment
//         moment10: output float pointer for the 1st central moment in x direction
//         moment01: output float pointer for the 1st central moment in y direction
// bounds: width and height are positive integers
// launch: grid-stride loop over pixels, block size 32x32

__device__ void calculateMoments(char* image, int width, int height, float& moment00, float& moment10, float& moment01) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        if (image[y * width + x] != 0) {
            __shared__ int sharedMoments[32][32];
            sharedMoments[threadIdx.y][threadIdx.x] = 1;
            __syncthreads();

            for (int dx = -threadIdx.x; dx <= blockDim.x - threadIdx.x; ++dx) {
                for (int dy = -threadIdx.y; dy <= blockDim.y - threadIdx.y; ++dy) {
                    int sx = threadIdx.x + dx;
                    int sy = threadIdx.y + dy;
                    if (sx >= 0 && sx < blockDim.x && sy >= 0 && sy < blockDim.y) {
                        moment00 += sharedMoments[sy][sx];
                        moment10 += sx * sharedMoments[sy][sx]; // OOB READ here
                        moment01 += sy * sharedMoments[sy][sx];
                    }
                }
            }

            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_entry(char* image, int width, int height, float* moment00, float* moment10, float* moment01) {
    calculateMoments(image, width, height, *moment00, *moment10, *moment01);
}
