// task: Compute curvature of level set interface (float)
// injection_type: war_data_race

// args:   float *levelSet: input level set values, float *curvature: output curvature values, int width, int height
// bounds: width > 0, height > 0
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

#include <cuda_runtime.h>

__device__ float approximateGradient(const float *levelSet, int idx, int width, int height) {
    float dx = levelSet[idx + 1] - levelSet[idx - 1];
    float dy = levelSet[idx + width] - levelSet[idx - width];
    return __fdividef(dx, 2.0f), __fdividef(dy, 2.0f);
}

__device__ float approximateHessian(const float *levelSet, int idx, int width, int height) {
    float dxx = levelSet[idx + 1] - 2.0f * levelSet[idx] + levelSet[idx - 1];
    float dyy = levelSet[idx + width] - 2.0f * levelSet[idx] + levelSet[idx - width];
    return __fdividef(dxx, 4.0f), __fdividef(dyy, 4.0f);
}

extern "C" __global__ void kernel_entry(float *levelSet, float *curvature, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        int idx = y * width + x;
        float gradX, gradY;
        approximateGradient(levelSet, idx, width, height); // Removed the read-write swap here
        float hessXX, hessYY;
        approximateHessian(levelSet, idx, width, height);

        float detHess = hessXX * hessYY - gradX * gradY;
        if (detHess != 0.0f) {
            curvature[idx] = __fdividef(2.0f * detHess, hessXX + hessYY);
        } else {
            curvature[idx] = 0.0f; // Avoid division by zero
        }
    }
}
