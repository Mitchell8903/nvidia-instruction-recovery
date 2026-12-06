// task: Disparity map refinement using robust statistics (float, M-estimator)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* disparities, float* weights, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float d = disparities[idx];
    float w = weights[idx];

    __shared__ float shared_disparities[16][16];
    shared_disparities[threadIdx.y][threadIdx.x] = d;
    // Removed __syncthreads()

    float sum_d = 0.0f;
    float sum_w = 0.0f;

    for (int dy = -7; dy <= 7; ++dy) {
        for (int dx = -7; dx <= 7; ++dx) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= width || ny >= height) continue;

            long long ni = ny * width + nx;
            float nd = disparities[ni];
            float nw = weights[ni];

            sum_d += nd * nw;
            sum_w += nw;
        }
    }

    __syncthreads();

    disparities[idx] = sum_d / sum_w;
}
