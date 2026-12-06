// task: Direct Conv, 3D input, 3D kernel, half
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   i_input: pointer to input data, dimensions in x, y, z
// bounds: x_in * y_in * z_in > 0, x_ker * y_ker * z_ker > 0
// launch: (x_out, y_out, z_out) = ((x_in + x_ker - 1) / x_ker, (y_in + y_ker - 1) / y_ker, (z_in + z_ker - 1) / z_ker)
extern "C" __global__ void kernel_entry(float* i_input, const int x_in, const int y_in, const int z_in,
                                       float* o_output, const int x_out, const int y_out, const int z_out,
                                       float* k_kernel, const int x_ker, const int y_ker, const int z_ker) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= x_out || y >= y_out || z >= z_out) return;

    float sum = 0.0f;
    for (int k_z = 0; k_z < x_ker; ++k_z) {
        int in_z = z * x_ker + k_z - x_ker / 2;
        if (in_z < 0 || in_z >= z_in) continue;

        for (int k_y = 0; k_y < y_ker; ++k_y) {
            int in_y = y * y_ker + k_y - y_ker / 2;
            if (in_y < 0 || in_y >= y_in) continue;

            for (int k_x = 0; k_x < x_ker; ++k_x) {
                int in_x = x * x_ker + k_x - x_ker / 2;
                if (in_x < 0 || in_x >= x_in) continue;

                sum += i_input[in_z * y_in * x_in + in_y * x_in + in_x] * k_kernel[k_z * y_ker * x_ker + k_y * x_ker + k_x];
            }
        }
    }

    o_output[z * y_out * x_out + y * x_out + x] = sum;  // Removed __syncthreads() here
}
