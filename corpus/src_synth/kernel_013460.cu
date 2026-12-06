// task: Apply motion blur to a 3D volume (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* volume, float* output, int width, int height, int depth, float* motionVectors) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float sum = 0.0f;
    float weightSum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                const long long idx = x + i + width * (y + j + height * (z + k));
                if (idx < 0 || idx >= width * height * depth) continue;

                float motionX = motionVectors[2 * idx];
                float motionY = motionVectors[2 * idx + 1];
                float distance = sqrt(motionX * motionX + motionY * motionY);
                float weight = exp(-distance * distance);

                sum += volume[idx] * weight;
                weightSum += weight;
            }
        }
    }

    output[x + width * (y + height * z)] = sum / weightSum;
}
