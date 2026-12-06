// task: FEM compute divergence of vector field (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u_x, float* u_y, float* div_u, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long offset_x = idx + 1;
        const long long offset_y = idy + 1;

        if (offset_x < width && offset_y < height) {
            const float u_x_center = u_x[idy * width + idx];
            const float u_x_right = u_x[idy * width + offset_x];

            const float u_y_center = u_y[idy * width + idx];
            const float u_y_down = u_y[(offset_y - 1) * width + idx];

            div_u[idy * width + idx] = (u_x_right - u_x_center) - (u_y_down - u_y_center);
        } else {
            div_u[idy * width + idx] = 0.0f;
        }
    }
}
