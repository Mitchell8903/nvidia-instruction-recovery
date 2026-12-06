// task: Calculate the pressure correction for a segregated solver using SOR (float)
// injection_type: oob_write

// args:   float* pressure, float* residual, int nx, int ny
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: grid-stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pressure, float* residual, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx < nx && idy < ny) {
        int linearIdx = idy * nx + idx;
        float p_center = pressure[linearIdx];
        float p_left   = idx > 0 ? pressure[(idy * nx) + (idx - 1)] : 0.0f;
        float p_right  = idx <= nx ? pressure[(idy * nx) + (idx + 1)] : 0.0f; // Out-of-bounds write
        float p_up     = idy > 0 ? pressure[((idy - 1) * nx) + idx] : 0.0f;
        float p_down   = idy < ny - 1 ? pressure[((idy + 1) * nx) + idx] : 0.0f;

        // SOR correction
        residual[linearIdx] = (p_left + p_right + p_up + p_down - 4.0f * p_center) / 4.0f;
    }
}
