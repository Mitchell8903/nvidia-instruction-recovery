// task: Reduction sum of squared differences (SSD) for two images
// injection_type: safe

#include <cuda_runtime.h>

// args:   img1 - pointer to input image 1 data
//        img2 - pointer to input image 2 data
//        width - width of the images (in pixels)
//        height - height of the images (in pixels)
// bounds: width and height are positive integers, img1 and img2 point to valid memory
// launch: grid-stride loop over pixels, block size should be at least 32x32 for efficiency

extern "C" __global__ void kernel_entry(char* img1, char* img2, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ char sharedImg1[32][32];
    __shared__ char sharedImg2[32][32];

    sharedImg1[threadIdx.y][threadIdx.x] = img1[idy * width + idx];
    sharedImg2[threadIdx.y][threadIdx.x] = img2[idy * width + idx];

    __syncthreads();

    if (threadIdx.x < 32 && threadIdx.y < 32) {
        float diff = static_cast<float>(sharedImg1[threadIdx.y][threadIdx.x]) - sharedImg2[threadIdx.y][threadIdx.x];
        float ssd = diff * diff;
        __syncthreads();

        // Reduction sum across threads
        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                sharedImg1[threadIdx.y][threadIdx.x] += sharedImg1[threadIdx.y][threadIdx.x + s];
            }
            __syncthreads();
        }

        for (int s = blockDim.y / 2; s > 0; s /= 2) {
            if (threadIdx.y < s) {
                sharedImg2[threadIdx.y][threadIdx.x] += sharedImg2[threadIdx.y + s][threadIdx.x];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0 && threadIdx.y == 0) {
            img1[idy * width + idx] = static_cast<char>(sharedImg1[0][0]);
        }
    }
}
