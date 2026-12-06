// task: Disparity refinement using inverse distance weighting (int16, hole filling)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input disparity map, dst: output disparity map, weights: precomputed weights, width: image width, height: image height
// bounds: src and dst must be at least width*height in size, weights is width*(height-1) in size
// launch: width blocks per grid, 1 block per row

__device__ float safe_divide(float num, float den) {
    return (den == 0.0f) ? 0.0f : (num / den);
}

extern "C" __global__ void kernel_entry(const short* src, short* dst, const float* weights, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    if (y == 0 || y == height - 1) {
        dst[idx] = src[idx];
        return;
    }

    float sum_weights = 0.0f;
    short sum_disparity = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        int nx = x + dx;
        if (nx >= 0 && nx < width) {
            for (int dy = -1; dy <= 1; ++dy) {
                if (dy == 0 || dy == y - 1 || dy == y + 1) continue;

                int ny = y + dy;
                long long w_idx = static_cast<long long>(y * width + nx) * 3 + dy; // Out-of-bounds write here
                float weight = weights[w_idx];

                if (weight != 0.0f) {
                    sum_weights += weight;
                    sum_disparity += static_cast<int>(src[ny * width + nx]) * weight;
                }
            }
        }
    }

    dst[idx] = static_cast<short>(safe_divide(sum_disparity, sum_weights));
}
