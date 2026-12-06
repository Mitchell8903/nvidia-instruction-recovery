// task: Simulate wave propagation in a heterogeneous medium (float, varying wave speed per cell)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* u_in  - input wave data (read-only)
//        float* v_out - output wave data (write-only)
//        float* c    - wave speeds per cell (read-only)
// bounds: u_in and u_out have dimensions (nx, ny), c has dimension (nx-1, ny-1)
// launch: (gridDim.x * blockDim.x) >= nx, (gridDim.y * blockDim.y) >= ny
extern "C" __global__ void kernel_entry(float* u_in, float* v_out, float* c, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    __shared__ float u[2][2];
    u[0][0] = u_in[y * nx + x - 1];
    u[0][1] = u_in[y * nx + x];
    u[1][0] = u_in[(y + 1) * nx + x - 1];
    u[1][1] = u_in[(y + 1) * nx + x];

    float dx = c[y * (nx - 1) + x];
    float dt = 1.0f / dx;

    v_out[y * nx + x + 1] = (u[1][1] + u[0][1] + u[1][0] + u[0][0]) * dt; // Out-of-bounds write
}
