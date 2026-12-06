// task: Update a half precision velocity field using the pressure gradient term
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   velocity_field, pressure_gradient, dt
// bounds: velocity_field is 2D array with dimensions (x_size, y_size)
//         pressure_gradient is 2D array with dimensions (x_size, y_size)
// launch: grid stride loop over the entire field

extern "C" __global__ void kernel_entry(float* velocity_field, float* pressure_gradient, int x_size, int y_size, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= x_size || idy >= y_size) return;

    __shared__ float sh_pressure_gradient[16][16];

    int tx = threadIdx.x % 16;
    int ty = threadIdx.y % 16;

    if (tx < x_size && ty < y_size) {
        sh_pressure_gradient[ty][tx] = pressure_gradient[ty * x_size + tx];
    } else {
        sh_pressure_gradient[ty][tx] = 0.0f;
    }

    // Removed __syncthreads()

    float v_x = velocity_field[(idy * x_size + idx) * 2];
    float v_y = velocity_field[(idy * x_size + idx) * 2 + 1];

    if (idx > 0 && idy > 0 && idx < x_size - 1 && idy < y_size - 1) {
        v_x += dt * (sh_pressure_gradient[ty][tx] - sh_pressure_gradient[ty][tx - 1]);
        v_y += dt * (sh_pressure_gradient[ty][tx] - sh_pressure_gradient[ty - 1][tx]);
    }

    velocity_field[(idy * x_size + idx) * 2] = v_x;
    velocity_field[(idy * x_size + idx) * 2 + 1] = v_y;
}
