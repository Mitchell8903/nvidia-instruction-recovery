// task: Compute Euclidean distance transform on a binary 3D volume (int8 to float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src (input 3D volume of int8), dst (output 3D volume of float)
// bounds: src is a cube with dimensions WxWxW, dst has the same dimensions and layout as src
// launch: grid stride loop with block size W/WB x W/WB x W/WB, where WB should be a divisor of W

extern "C" __global__ void kernel_entry(int8_t* src, float* dst, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * W * W) return;

    int x = idx % W;
    int y = (idx / W) % W;
    int z = idx / (W * W);

    float min_dist = __FLT_MAX__;
    for (int dx = -1; dx <= 2; ++dx) {
        for (int dy = -1; dy <= 2; ++dy) {
            for (int dz = -1; dz <= 2; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx < 0 || nx >= W || ny < 0 || ny >= W || nz < 0 || nz >= W) continue;

                float dist = static_cast<float>(src[nx + ny * W + nz * W * W]);
                if (dist < min_dist) {
                    min_dist = dist;
                }
            }
        }
    }

    dst[idx] = min_dist;
}
