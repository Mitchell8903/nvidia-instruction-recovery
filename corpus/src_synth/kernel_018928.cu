// task: Compute fused (Ix_sq, Iy_sq, IxIy) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float compute_squared(float x) {
    return x * x;
}

__device__ float compute_product(float x, float y) {
    return x * y;
}

extern "C" __global__ void kernel_entry(
    const float* Ix, float* Ix_sq,
    const float* Iy, float* Iy_sq,
    const float* IxIy, float* IxIy_res,
    int width, int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = idx % width;
        int y = idx / width;

        float ix_val = Ix[y * width + x];
        float iy_val = Iy[y * width + x];

        Ix_sq[y * width + x] = compute_squared(ix_val);
        Iy_sq[y * width + x] = compute_squared(iy_val);

        if (x < 128) { // <-- Introduce divergent barrier
            __syncthreads();
        }

        IxIy_res[y * width + x] = compute_product(ix_val, iy_val);
    }
}
