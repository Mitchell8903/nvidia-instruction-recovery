// task: Apply reflecting boundaries (float) by reversing velocity components on collision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: input velocities, v: output velocities, nx: number of grid points in x dimension, ny: number of grid points in y dimension
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: (nx+16)/16 * (ny+16)/16, 16*16

extern "C" __global__ void kernel_entry(float* u, float* v, int nx, int ny) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        // Reflecting boundaries in x and y directions
        if (i == 0 || i == nx - 1) {
            v[(j * nx + i) * 2] = -u[(j * nx + i) * 2]; // Non-atomic write instead of atomicAdd
        }
        if (j == 0 || j == ny - 1) {
            v[(j * nx + i) * 2 + 1] = -u[(j * nx + i) * 2 + 1]; // Non-atomic write instead of atomicExch
        } else {
            v[(j * nx + i) * 2] = u[(j * nx + i) * 2];
            v[(j * nx + i) * 2 + 1] = u[(j * nx + i) * 2 + 1];
        }
    }
}
