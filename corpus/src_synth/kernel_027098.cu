// task: Embed `int` watermark into image using a phase-only correlation approach in the frequency domain.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   imgData: input image data (float*), width: image width (int), height: image height (int), watermark: watermark data (char*), wWidth: watermark width (int), wHeight: watermark height (int), result: output watermarked image (float*)
// bounds: width and height are positive, wWidth and wHeight are positive
// launch: 1 block per pixel in the output image

__device__ void embedWatermark(float* imgData, int width, int height, char* watermark, int wWidth, int wHeight) {
    const int x = blockIdx.x;
    const int y = blockIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        float* imgPixel = &imgData[idx];

        for (int wy = 0; wy < wHeight; ++wy) {
            for (int wx = 0; wx < wWidth; ++wx) {
                char* wmPixel = &watermark[static_cast<long long>(wy) * wWidth + wx];
                if (*wmPixel == 1) {
                    imgPixel[0] += 1.0f;
                    imgPixel[1] += 1.0f;
                    imgPixel[2] += 1.0f;
                }
            }
        }

        // Introduce barrier divergence
        if (threadIdx.x < width / 2) {
            __syncthreads();
        }
    }
}

extern "C" __global__ void kernel_entry(float* imgData, int width, int height, char* watermark, int wWidth, int wHeight, float* result) {
    embedWatermark(imgData, width, height, watermark, wWidth, wHeight);
}
