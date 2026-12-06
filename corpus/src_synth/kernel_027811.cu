// task: Pixel-level motion estimation for dense optical flow (float, L2 hints)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcImg: source image data, destImg: destination image data, flowFieldX: output flow field X component, flowFieldY: output flow field Y component, width: image width, height: image height
// bounds: width and height are positive integers
// launch: grid stride loop over pixels

extern "C" __global__ void kernel_entry(float* srcImg, float* destImg, float* flowFieldX, float* flowFieldY, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idxSrc = y * width + x;
        float srcPixel = srcImg[idxSrc];

        float minDist = __FLT_MAX__;
        long long bestX = 0, bestY = 0;

        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    long long idxDest = ny * width + nx;
                    float destPixel = destImg[idxDest];

                    float dist = fabs(srcPixel - destPixel);
                    if (dist < minDist) {
                        minDist = dist;
                        bestX = nx;
                        bestY = ny;
                    }
                }
            }
        }

        // Removed __syncthreads() to introduce WAR race
        flowFieldX[idxSrc] = static_cast<float>(bestX - x);
        flowFieldY[idxSrc] = static_cast<float>(bestY - y);
    }
}
