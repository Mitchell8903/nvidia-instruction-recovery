// task: LBM Zou-He boundary condition application (D2Q9, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input velocity field, out: output velocity field, density: fluid density, nx: grid size x, ny: grid size y, dt: time step
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+1)*(ny+1) blocks of (1,1)
extern "C" __global__ void kernel_entry(float* in, float* out, const float* density, int nx, int ny, float dt) {
    const int i = blockIdx.x - 1;
    const int j = blockIdx.y - 1;

    if (i >= 0 && i < nx && j >= 0 && j < ny) {
        const int idx = j * nx + i;

        // Apply boundary conditions
        if (i == 0) { // Left boundary
            out[idx * 9 + 5] = in[idx * 9 + 1];
            out[idx * 9 + 6] = in[idx * 9 + 7];
            out[idx * 9 + 8] = in[idx * 9 + 0];
        }
        if (i == nx - 1) { // Right boundary
            out[idx * 9 + 3] = in[idx * 9 + 5];
            out[idx * 9 + 4] = in[idx * 9 + 6];
            out[idx * 9 + 7] = in[idx * 9 + 8];
        }
        if (j == 0) { // Bottom boundary
            out[idx * 9 + 1] = in[idx * 9 + 3];
            out[idx * 9 + 2] = in[idx * 9 + 4];
            out[idx * 9 + 5] = in[idx * 9 + 8];
        }
        if (j == ny - 1) { // Top boundary
            out[idx * 9 + 3] = in[idx * 9 + 1];
            out[idx * 9 + 4] = in[idx * 9 + 2];
            out[idx * 9 + 7] = in[idx * 9 + 5];
        }

        // Copy internal cells
        for (int q = 0; q < 9; ++q) {
            out[idx * 9 + q] = in[idx * 9 + q];
        }
    }

    __syncthreads(); // Injected barrier divergence
}
