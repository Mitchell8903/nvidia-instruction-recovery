// task: Advect `float` passive scalar using a `double` precision donor cell scheme.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   U - input velocity field, V - output scalar field, S - source scalar field
// bounds: u, v, s are 2D arrays with dimensions nx, ny; all arrays have padding for boundary conditions
// launch: grid-stride loop over (nx, ny); block size must be at least (16, 16)

__device__ float donor_cell(float* U, float* V, double S, int idx, int idy, int nx, int ny) {
    const int dx[4] = {0, 0, -1, 1};
    const int dy[4] = {-1, 1, 0, 0};
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int x = idx + dx[i];
        int y = idy + dy[i];
        if (x >= 0 && x < nx && y >= 0 && y < ny) {
            float u = U[y * nx + x];
            float v = V[y * nx + x];
            sum += S / (u * u + v * v);
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* U, float* V, double* S, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    // WAW data race vulnerability introduced here
    V[idy * nx + idx] = donor_cell(U, V, S[idy * nx + idx], idx, idy, nx, ny);
    V[idy * nx + idx] = donor_cell(U, V, S[idy * nx + idx], idx, idy, nx, ny); // Added a second write
}
