// task: Update `float` ocean current from geostrophic balance using pressure gradients.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p_in (input pressure grid), q_out (output geostrophic current grid), dx (grid spacing in x direction), dy (grid spacing in y direction), dt (time step)
// bounds: p_in and q_out are 2D grids of size [ny][nx], dx and dy are floats, dt is float
// launch: <launch contract>

extern "C" __global__ void kernel_entry(const float* p_in, float* q_out, int nx, int ny, float dx, float dy, float dt) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    // Compute gradients
    float dpdx = 0.0f;
    float dpdy = 0.0f;

    if (x > 0 && x < nx - 1) {
        dpdx = (p_in[y * nx + (x + 1)] - p_in[y * nx + (x - 1)]) / (2 * dx);
    }
    if (y > 0 && y < ny - 1) {
        dpdy = (p_in[(y + 1) * nx + x] - p_in[(y - 1) * nx + x]) / (2 * dy);
    }

    // Compute geostrophic current
    float u = -dpdy;
    float v = dpdx;

    // Update ocean current
    q_out[y * nx + x] += u * dt;  // Removed __syncthreads()
}
