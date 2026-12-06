// task: Compute Horn-Schunck spatial average using warp-level shuffles (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   I1: input image 1, I2: input image 2, u: optical flow x component, v: optical flow y component
// bounds: I1 and I2 are width*height floats, u and v are width*height floats, width > 0, height > 0
// launch: grid-stride loop over pixels, block size must be at least 32x1 for warp-level shuffles

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* I1, float* I2, float* u, float* v, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int offset = idy * width + idx;

        float sum_u = 0.0f, sum_v = 0.0f, count = 0.0f;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int nx = idx + x, ny = idy + y;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum_u += u[ny * width + nx];
                    sum_v += v[ny * width + nx];
                    count += 1.0f;
                }
            }
        }

        // OOB WRITE: out of bounds write
        u[offset + 1] = warp_reduce(sum_u / count);
        v[offset + 1] = warp_reduce(sum_v / count);
    }
}
