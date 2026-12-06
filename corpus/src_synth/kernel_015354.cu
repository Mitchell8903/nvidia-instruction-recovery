// task: Propagate `double` cosmic rays through a `float` magnetic field grid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cr_coords - 2D float array of cosmic ray coordinates [x, y]
// bounds: cr_coords is at least grid_size x grid_size elements
// launch: grid_size x grid_size threads
extern "C" __global__ void kernel_entry(double* cr_coords, const float* field, int grid_size) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_size || y >= grid_size) return;

    __shared__ float shared_field[16][16];

    // Load field into shared memory with bounds checking
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < grid_size && sy >= 0 && sy < grid_size) {
                shared_field[i+1][j+1] = field[sy * grid_size + sx];
            } else {
                shared_field[i+1][j+1] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Propagate cosmic ray through magnetic field
    float dx = cr_coords[y * grid_size * 2 + x * 2];
    float dy = cr_coords[y * grid_size * 2 + x * 2 + 1];
    double mag_field = (shared_field[0][0] + shared_field[0][2] +
                        shared_field[2][0] + shared_field[2][2]) / 4.0f;

    dx += mag_field * dy;
    dy -= mag_field * dx;

    cr_coords[y * grid_size * 2 + x * 2] = dx;
    cr_coords[y * grid_size * 2 + x * 2 + 1] = dy; // Out-of-bounds write here
}
