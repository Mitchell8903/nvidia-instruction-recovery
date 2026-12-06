// task: Bilinear interpolation for 2D sparse data into dense grid (float, atomic writes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   xq: query x coordinate, yq: query y coordinate, vq: value at query point, w1: weight for first neighbor, w2: weight for second neighbor, w3: weight for third neighbor, w4: weight for fourth neighbor, dx1: x displacement to first neighbor, dy1: y displacement to first neighbor, dx2: x displacement to second neighbor, dy2: y displacement to second neighbor, dx3: x displacement to third neighbor, dy3: y displacement to third neighbor, dx4: x displacement to fourth neighbor, dy4: y displacement to fourth neighbor
// bounds: 0 <= xq < W, 0 <= yq < H, W and H are dimensions of the dense grid, sparse data is defined in a smaller range [0, w_max] and [0, h_max]
// launch: (W + Bx - 1) / Bx, (H + By - 1) / By, 1

extern "C" __global__ void kernel_entry(
    float xq,
    float yq,
    float vq,
    float w1,
    float w2,
    float w3,
    float w4,
    int dx1,
    int dy1,
    int dx2,
    int dy2,
    int dx3,
    int dy3,
    int dx4,
    int dy4,
    float* __restrict__ output,
    int W,
    int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W || y >= H) return;

    // Compute the weights and positions for bilinear interpolation
    float wx1 = w1, wy1 = w1;
    float wx2 = w2, wy2 = w2;
    float wx3 = w3, wy3 = w3;
    float wx4 = w4, wy4 = w4;

    int ix1 = x + dx1; if (ix1 < 0 || ix1 >= W) wx1 = 0.0f;
    int iy1 = y + dy1; if (iy1 < 0 || iy1 >= H) wy1 = 0.0f;
    int ix2 = x + dx2; if (ix2 < 0 || ix2 >= W) wx2 = 0.0f;
    int iy2 = y + dy2; if (iy2 < 0 || iy2 >= H) wy2 = 0.0f;
    int ix3 = x + dx3; if (ix3 < 0 || ix3 >= W) wx3 = 0.0f;
    int iy3 = y + dy3; if (iy3 < 0 || iy3 >= H) wy3 = 0.0f;
    int ix4 = x + dx4; if (ix4 < 0 || ix4 >= W) wx4 = 0.0f;
    int iy4 = y + dy4; if (iy4 < 0 || iy4 >= H) wy4 = 0.0f;

    // Perform bilinear interpolation
    float v1 = (ix1 >= 0 && ix1 < W && iy1 >= 0 && iy1 < H) ? output[iy1 * W + ix1] : 0.0f;
    float v2 = (ix2 >= 0 && ix2 < W && iy2 >= 0 && iy2 < H) ? output[iy2 * W + ix2] : 0.0f;
    float v3 = (ix3 >= 0 && ix3 < W && iy3 >= 0 && iy3 < H) ? output[iy3 * W + ix3] : 0.0f;
    float v4 = (ix4 >= 0 && ix4 < W && iy4 >= 0 && iy4 < H) ? output[iy4 * W + ix4] : 0.0f;

    float interpolated_value = wx1 * wy1 * v1 + wx2 * wy2 * v2 + wx3 * wy3 * v3 + wx4 * wy4 * v4;

    // Write the result to the output array
    if (threadIdx.x < W) __syncthreads(); // Introduce barrier divergence
    atomicAdd(&output[y * W + x], interpolated_value);
}
