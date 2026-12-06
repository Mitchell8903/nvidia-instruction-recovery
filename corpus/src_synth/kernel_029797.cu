// task: JFA propagation, storing normalized site coordinates (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float normalize(float x) {
    return fminf(fmaxf(x, -1.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(float* pos, float* norm_pos, int nx, int ny, int nz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    const int x = static_cast<int>(idx % nx);
    const int y = static_cast<int>((idx / nx) % ny);
    const int z = static_cast<int>(idx / (nx * ny));

    float nx_pos = normalize(pos[idx]);
    norm_pos[idx + 1] = nx_pos; // Out-of-bounds write
}
