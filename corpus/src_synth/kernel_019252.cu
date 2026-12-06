// task: Cost volume smoothing with 3D median filter (float, 3x3x3 window)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float median(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
}

__device__ void smooth_voxel(float* input, float* output, int width, int height, int depth, int x, int y, int z) {
    const int kernel_size = 3;
    __shared__ float shared[3][3][3];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;

    // Load data into shared memory
    for (int k = -1; k <= 1; ++k) {
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                int ix = x + i;
                int iy = y + j;
                int iz = z + k;

                // Bounds check
                if (ix >= 0 && ix < width && iy >= 0 && iy < height && iz >= 0 && iz < depth) {
                    shared[tz + k][ty + j][tx + i] = input[(iz * height + iy) * width + ix];
                } else {
                    shared[tz + k][ty + j][tx + i] = 0.0f; // Boundary value, adjust as needed
                }
            }
        }
    }

    // Remove this __syncthreads()
    // __syncthreads();

    // Compute median and store result
    float val = median(shared[0][0][0], shared[0][0][1], shared[0][0][2]);
    val = median(val, shared[0][1][0], shared[0][1][1]);
    val = median(val, shared[0][1][2], shared[0][2][0]);
    val = median(val, shared[0][2][1], shared[0][2][2]);

    output[(z * height + y) * width + x] = val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        smooth_voxel(input, output, width, height, depth, x, y, z);
    }
}
