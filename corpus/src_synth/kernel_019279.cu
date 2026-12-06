// task: Disparity map scaling and offset (float to float, D_out = D_in * scale + offset)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float clamp(float v, float min_val, float max_val) {
    return fmaxf(fminf(v, max_val), min_val);
}

extern "C" __global__ void kernel_entry(
    float* D_in,
    float* D_out,
    int W,
    int H,
    float scale,
    float offset
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < W && idy < H) {
        long long linear_idx = idy * W + idx;
        D_out[linear_idx] = clamp(D_in[linear_idx] * scale + offset, 0.0f, 1.0f);
        
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
