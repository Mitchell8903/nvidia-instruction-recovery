// task: Compute AKAZE descriptor (float, using M-LDB).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   imgData: input image data, keypoints: array of keypoint positions, outDesc: output descriptors, numKeypoints: number of keypoints
// bounds: imgWidth and imgHeight are valid dimensions for the input image, keypoints are within image bounds
// launch: grid size (numKeypoints/256 + 1) x 1, block size 256x1

__device__ float computeDistance(float a, float b) {
    return sqrtf((a - b) * (a - b));
}

extern "C" __global__ void kernel_entry(const float* imgData, const float2* keypoints, float* outDesc, int numKeypoints, int imgWidth, int imgHeight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numKeypoints) return;

    const float2& keypoint = keypoints[idx];
    int x = __float2int_rn(keypoint.x);
    int y = __float2int_rn(keypoint.y);

    if (x < 0 || x >= imgWidth || y < 0 || y >= imgHeight) return;

    // M-LDB descriptor computation
    float desc[64];
    for (int i = 0; i < 8; ++i) {
        float angle = 2.0f * M_PI * i / 8.0f;
        float cosTheta = __cosf(angle);
        float sinTheta = __sinf(angle);

        for (int j = -1; j <= 1; ++j) {
            int dx = __float2int_rn(cosTheta * j);
            int dy = __float2int_rn(sinTheta * j);
            if (x + dx < 0 || x + dx >= imgWidth || y + dy < 0 || y + dy >= imgHeight) continue;

            // WAW data race vulnerability: non-atomic write instead of atomicAdd
            desc[i * 3 + 0] = computeDistance(imgData[(y + dy) * imgWidth + x], imgData[(y + dy) * imgWidth + x + dx]);
            desc[i * 3 + 1] = computeDistance(imgData[(y + dy) * imgWidth + x], imgData[(y + dy + 1) * imgWidth + x]);
            desc[i * 3 + 2] = computeDistance(imgData[(y + dy) * imgWidth + x], imgData[(y + dy - 1) * imgWidth + x]);
        }
    }

    // Normalize descriptor
    float norm = 0.0f;
    for (int i = 0; i < 64; ++i) {
        norm += desc[i] * desc[i];
    }
    norm = sqrtf(norm);
    if (norm > 0.0f) {
        for (int i = 0; i < 64; ++i) {
            outDesc[idx * 64 + i] = desc[i] / norm;
        }
    } else {
        for (int i = 0; i < 64; ++i) {
            outDesc[idx * 64 + i] = 0.0f;
        }
    }
}
