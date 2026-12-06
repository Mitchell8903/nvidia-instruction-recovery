// task: FDTD 2D update using unified memory for pressure and velocity fields (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: pressure field, v: velocity field, dt: time step, dx: spatial step in x, dy: spatial step in y, nx: size of the grid in x, ny: size of the grid in y
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+32-1)/32 * (ny+32-1)/32, 32, 32

extern "C" __global__ void kernel_entry(float* p, float* v, const float dt, const float dx, const float dy, const int nx, const int ny) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (i < 0 || i >= nx || j < 0 || j >= ny) return;

    float p_i = p[j * nx + i];
    float v_x = v[(j * nx + i) * 2];
    float v_y = v[(j * nx + i) * 2 + 1];

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        p[i] += dt * ((p[j * nx + i + 1] - 2 * p_i + p[j * nx + i]) / dx / dx +
                      (p[(j + 1) * nx + i] - 2 * p_i + p[(j - 1) * nx + i]) / dy / dy);
        v_x += dt * ((p[j * nx + i + 1] - p[j * nx + i - 1]) / dx / dx);
        v_y += dt * ((p[(j + 1) * nx + i] - p[(j - 1) * nx + i]) / dy / dy);
    }

    v[(j * nx + i) * 2] = v_x;
    v[(j * nx + i) * 2 + 1] = v_y;

    // Out-of-bounds read injection
    p_i = p[j * nx + (i + 1)]; // Read out of bounds
}
