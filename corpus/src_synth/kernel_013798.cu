// task: 4D image volume motion estimation, float, block matching algorithm
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input 3D volume), ref (reference 3D volume), out (output disparity map)
// bounds: src and ref have dimensions [NX, NY, NZ], out has dimensions [NX-BS+1, NY-BS+1, NZ]
// launch: gridDim = ((NX - BS + 1) / BS, (NY - BS + 1) / BS, NZ), blockDim = (BS, BS, 1)
extern "C" __global__ void kernel_entry(float* src, float* ref, float* out, int NX, int NY, int NZ, int BS) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int x = bx * BS + tx;
    const int y = by * BS + ty;
    const int z = bz;

    if (x >= NX - BS + 1 || y >= NY - BS + 1) {
        return;
    }

    float min_diff = __FLT_MAX__;
    float best_dx = 0.0f;
    float best_dy = 0.0f;

    for (int dx = -BS; dx <= BS; ++dx) {
        for (int dy = -BS; dy <= BS; ++dy) {
            int sx = x + dx;
            int sy = y + dy;

            if (sx >= NX || sy >= NY) {
                continue;
            }

            float diff = 0.0f;
            for (int dz = 0; dz < NZ; ++dz) {
                int idx_src = z * NX * NY + sy * NX + sx;
                int idx_ref = z * NX * NY + y * NX + x;

                diff += fabsf(src[idx_src] - ref[idx_ref]);
            }

            if (diff < min_diff) {
                min_diff = diff;
                best_dx = dx;
                best_dy = dy;
            }
        }
    }

    out[z * (NX - BS + 1) * (NY - BS + 1) + y * (NX - BS + 1) + x] = best_dx * BS; // Removed __syncthreads()
}
