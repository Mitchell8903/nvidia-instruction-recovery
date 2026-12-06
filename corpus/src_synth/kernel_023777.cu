// task: FDM for 2D Vlasov equation (advection in velocity space, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in[gridSize][vGridSize]: input grid, out[gridSize][vGridSize]: output grid, dx: spatial step size, dv: velocity step size
// bounds: gridSize > 0, vGridSize > 0, dx > 0, dv > 0
// launch: gridSize x vGridSize threads per block

extern "C" __global__ void kernel_entry(float* in, float* out, float dx, float dv) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    const int vi = blockIdx.y * blockDim.y + threadIdx.y;

    if (gi >= gridDim.x || vi >= gridDim.y) return;

    long long idx_in = static_cast<long long>(gi) * gridDim.y + vi;
    out[idx_in] = in[idx_in];

    __syncthreads();

    float advection_x = -dx / dv * in[idx_in];
    float advection_y = 0.0f; // Assuming no advection in y direction for simplicity

    long long idx_out = static_cast<long long>(gi) * gridDim.y + vi;
    if (idx_out >= gridDim.x * gridDim.y) return;

    out[idx_out + 1] += advection_x; // Out-of-bounds write
}
