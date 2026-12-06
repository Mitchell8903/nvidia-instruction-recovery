// task: 2D FDM for linear advection using first-order upwind scheme (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u_in: input velocity field, u_out: output velocity field
// bounds: u_in and u_out are 2D arrays with dimensions [NX][NY]
// launch: gridDim.x * blockDim.x >= NX, gridDim.y * blockDim.y >= NY

__device__ float upwind(float u_L, float u_R) {
    return (u_L < 0) ? u_L : u_R;
}

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, int NX, int NY, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < NX && idy < NY) {
        const int iL = max(0, idx - 1);
        const int iR = min(NX - 1, idx);

        float u_L = u_in[idy * NX + iL];
        float u_R = u_in[idy * NX + iR];

        // Inject WAW data race by removing the atomicAdd and directly writing to u_out
        u_out[idy * NX + idx] = dt * upwind(u_L, u_R);
    }
}
