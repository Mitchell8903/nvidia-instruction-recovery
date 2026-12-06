// task: Bicubic 2D image interpolation using `__shfl_sync` for sharing 4x4 block of data in warp
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dest: output image data, width: image width, height: image height
// bounds: src is a valid pointer to at least (width * height) elements of type float
// launch: 1D grid with block size of 32 threads

__device__ float interpolate(float v00, float v01, float v10, float v11, float x, float y) {
    return ((1 - x) * (1 - y) * v00 + 
            (1 - x) * y * v01 +
            x * (1 - y) * v10 +
            x * y * v11);
}

extern "C" __global__ void kernel_entry(float* src, float* dest, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        __shared__ float block[4][4];

        // Load 4x4 block of data into shared memory
        int sx = x & ~3; // start index in source image
        int sy = y & ~3;
        for (int i = 0; i < 4 && sy + i < height; ++i) {
            float* row = src + (sy + i) * width + sx;
            for (int j = 0; j < 4 && sx + j < width; ++j) {
                block[i][j] = row[j];
            }
        }

        __syncthreads();

        // Interpolate the value at (x, y)
        float fx = x - sx;
        float fy = y - sy;
        float v00 = interpolate(block[0][0], block[0][1], block[1][0], block[1][1], fx, fy);
        float v01 = interpolate(block[0][2], block[0][3], block[1][2], block[1][3], fx, fy);
        float v10 = interpolate(block[2][0], block[2][1], block[3][0], block[3][1], fx, fy);
        float v11 = interpolate(block[2][2], block[2][3], block[3][2], block[3][3], fx, fy);

        // Inject WAW data race
        dest[idx] = idx;  // Plain non-atomic write instead of atomic operation

    }
}
