// task: Apply 3x3 Gaussian blur to 3-channel RGB float image (planar)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width: image width in pixels, height: image height in pixels, pitch: row pitch of the images in bytes
// bounds: src and dst must have enough space for width*height*3 floats. pitch must be at least width*4 bytes for both images.
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x) {
    return (1.0f / (2.5066282746310002f)) * exp(-(x * x) / 2.0f);
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int pitchSrc, int pitchDst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[3][3];
    int sharedX = threadIdx.x % 3;
    int sharedY = threadIdx.y % 3;

    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;
    float weightSum = 0.0f;

    for (int ky = -1; ky <= 1; ++ky) {
        int iy = y + ky;
        if (iy < 0 || iy >= height) continue;

        const float* srcRow = reinterpret_cast<const float*>((char*)src + iy * pitchSrc);
        float* sharedRow = &shared[sharedY][sharedX];

        for (int kx = -1; kx <= 1; ++kx) {
            int ix = x + kx;
            if (ix < 0 || ix >= width) continue;

            float weight = gaussian(kx * kx + ky * ky);
            sharedRow[kx + 1] = srcRow[ix * 3];
            sumR += sharedRow[kx + 1] * weight;
            sumG += srcRow[ix * 3 + 1] * weight;
            sumB += srcRow[ix * 3 + 2] * weight;
            weightSum += weight;
        }
    }

    // Remove the __syncthreads() here to introduce a RAW race
    // __syncthreads();

    dst[(y * pitchDst / sizeof(float)) + x * 3] = sumR / weightSum;
    dst[(y * pitchDst / sizeof(float)) + x * 3 + 1] = sumG / weightSum;
    dst[(y * pitchDst / sizeof(float)) + x * 3 + 2] = sumB / weightSum;
}
