// task: Bilinear 2D image interpolation with shared memory tile of 8x8 pixels (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, width: image width, height: image height, x: input x coordinate, y: input y coordinate, out: output interpolated value
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop

__device__ float bilinear_interpolate(const float* src, int width, int height, float x, float y) {
    int x1 = (int)x;
    int y1 = (int)y;
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float q11 = src[y1 * width + x1];
    float q12 = src[y2 * width + x1];
    float q21 = src[y1 * width + x2];
    float q22 = src[y2 * width + x2];

    float r1 = q11 + (q21 - q11) * (x - x1);
    float r2 = q12 + (q22 - q12) * (x - x1);

    return r1 + (r2 - r1) * (y - y1);
}

extern "C" __global__ void kernel_entry(const float* src, int width, int height, const float* coords, float* out, int num_coords) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_coords) {
        float x = coords[idx];
        float y = coords[idx + num_coords];

        __shared__ float tile[8][8];
        int tx = threadIdx.x % 8;
        int ty = threadIdx.y % 8;

        long long base_idx = ((long long)y / 8 * width + (long long)x / 8) * 64;
        tile[ty][tx] = src[base_idx + ty * width + tx];
        __syncthreads();

        float result = bilinear_interpolate(&tile[0][0], 8, 8, x - (long long)x / 8 * 8, y - (long long)y / 8 * 8);
        out[idx] = result;
    }
}
