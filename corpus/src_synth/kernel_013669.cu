// task: SPECT motion tracking parameter estimation, float, using image similarity metrics
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img1: Input image 1 (float), img2: Input image 2 (float), out: Output displacement (float)
// bounds: img1 and img2 are at least dimx x dimy in size, out is at least dimx x dimy in size
// launch: gridDim.x * blockDim.x >= dimx, gridDim.y * blockDim.y >= dimy

__device__ float euclidean_distance(float a, float b) {
    return sqrtf(a * a + b * b);
}

extern "C" __global__ void kernel_entry(const float* img1, const float* img2, float* out, int dimx, int dimy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimx || y >= dimy) {
        return;
    }

    float sum_diff = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= dimx || nx < 0 || ny >= dimy || ny < 0) {
                continue;
            }

            float diff = img1[ny * dimx + nx] - img2[y * dimx + x];
            // Non-atomic write instead of atomicAdd
            out[y * dimx + x] += euclidean_distance(diff, diff);
        }
    }

    // Removed the if (threadIdx.x == 0) guard that serialises writes from multiple threads to one slot

    out[y * dimx + x] /= 9.0f;
}
