// task: Compute viscosity force and write to separate X, Y, Z component arrays (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* viscosity_force_x, float* viscosity_force_y, float* viscosity_force_z,
                                        float* velocity_field_x, float* velocity_field_y, float* velocity_field_z,
                                        int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Compute indices
    long long idx_center = x + y * width + z * width * height;
    long long idx_left   = (x > 0) ? idx_center - 1 : idx_center;
    long long idx_right  = (x < width - 1) ? idx_center + 1 : idx_center;
    long long idx_up     = (y > 0) ? idx_center - width : idx_center;
    long long idx_down   = (y < height - 1) ? idx_center + width : idx_center;
    long long idx_back   = (z > 0) ? idx_center - width * height : idx_center;
    long long idx_front  = (z < depth - 1) ? idx_center + width * height : idx_center;

    // Compute viscosity force
    float dx_right = velocity_field_x[idx_right] - velocity_field_x[idx_center];
    float dy_up    = velocity_field_y[idx_up]    - velocity_field_y[idx_center];
    float dz_front = velocity_field_z[idx_front] - velocity_field_z[idx_center];

    float dx_left  = velocity_field_x[idx_center] - velocity_field_x[idx_left];
    float dy_down  = velocity_field_y[idx_center] - velocity_field_y[idx_down];
    float dz_back  = velocity_field_z[idx_center] - velocity_field_z[idx_back];

    viscosity_force_x[idx_right + 1] = dx_right + dx_left; // Out-of-bounds write
    viscosity_force_y[idx_up + 1]    = dy_up    + dy_down;
    viscosity_force_z[idx_front + 1] = dz_front + dz_back;

    __syncthreads();
}
