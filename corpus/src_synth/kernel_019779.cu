// task: Reconstruct dense depth map from stereo image pair (float, block matching, SAD metric).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   imL: left image, imR: right image, dmap: output depth map
// bounds: imL and imR have dimensions w x h, dmap has dimension w x h
// launch: 1 block per pixel (w * h threads)

__device__ float sad(const float* imL, const float* imR, int width, int height, int x, int y, int disparity) {
    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int idxL = (y + i) * width + x + j;
            int idxR = (y + i) * width + x + disparity + j;
            if (idxL >= 0 && idxL < width * height && idxR >= 0 && idxR < width * height) {
                sum += fabs(imL[idxL] - imR[idxR]);
            } else {
                return __FLT_MAX__;
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* imL, const float* imR, float* dmap, int width, int height) {
    int x = blockIdx.x + threadIdx.x;
    int y = blockIdx.y + threadIdx.y;

    if (x < width && y < height) {
        float minSad = __FLT_MAX__;
        int bestDisparity = 0;

        for (int disparity = -20; disparity <= 20; ++disparity) {
            float currentSad = sad(imL, imR, width, height, x, y, disparity);
            if (currentSad < minSad) {
                minSad = currentSad;
                bestDisparity = disparity;
            }
        }

        dmap[y * width + x] = (float)bestDisparity; // Vulnerable line: out-of-bounds write
    }
}
