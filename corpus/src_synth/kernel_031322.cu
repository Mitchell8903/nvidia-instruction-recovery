// task: Update component concentrations using explicit mass transfer (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   c_in[old component concentrations], r_diffusion[diffusion rates], dt[time step], nx[x dimension size], ny[y dimension size]
// bounds: 0 <= x < nx, 0 <= y < ny
// launch: (nx+32-1)/32 * (ny+32-1)/32, 32, 32

__device__ double calculate_diffusion(double c_in, double r_diffusion, double dt) {
    return c_in + r_diffusion * dt;
}

extern "C" __global__ void kernel_entry(double* c_out, const double* c_in, const double* r_diffusion, double dt, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 16;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 16;

    if (x < 0 || x >= nx || y < 0 || y >= ny) return;

    double c_new = calculate_diffusion(c_in[y*nx + x], r_diffusion[y*nx + x], dt);
    // WAW race: multiple threads write to the same memory address without coordination
    c_out[y*nx + x] = c_new;
}
