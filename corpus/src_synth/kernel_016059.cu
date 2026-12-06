// task: Compute total column longwave radiation flux (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* radiation, float* distances, float threshold, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_distances[16][16];
    shared_distances[threadIdx.y][threadIdx.x] = distances[y * width + x];

    float total_flux = 0.0f;
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            if (distance(x, y, 0.0f, j, i, 0.0f) <= threshold) {
                total_flux += radiation[i * width + j];
            }
        }
    }

    __shared__ float shared_total_flux[16];
    shared_total_flux[threadIdx.x] = total_flux;

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += shared_total_flux[i];
        }
        radiation[y * width + x] = sum;
    }
}
