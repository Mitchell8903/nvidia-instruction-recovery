// task: FEM compute current density (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: float pointer to displacement field, du: float pointer to strain field, q: float pointer to quadrature points, nq: int number of quadrature points, nx: int number of nodes in x direction, ny: int number of nodes in y direction
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nq
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, 1

extern "C" __global__ void kernel_entry(float* u, float* du, float* q, int nq, int nx, int ny) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny) return;

    for (int k = 0; k < nq; ++k) {
        const float ui = u[j * nx + i];
        const float dui = du[j * nx + i];

        // Compute strain and stress
        const float epsilon = dui;
        const float sigma = 1.0f * epsilon;

        // Update displacement field - out-of-bounds read
        q[k] += ui; // Change from u[i] to ui
    }
}
