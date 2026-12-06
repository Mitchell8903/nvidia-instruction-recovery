// task: Inverse trilinear interpolation to find source coordinates (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input 4D tensor, output_data: output array of interpolated values
// bounds: grid size is [x_dim, y_dim, z_dim], block size is [1, 1, 1]
// launch: global_size must be at least [x_dim * y_dim * z_dim, 1, 1]

__device__ float trilinear_interpolation(float* input_data, int x_dim, int y_dim, int z_dim, 
                                         float x, float y, float z) {
    int xi = __float2int_rn(x);
    int yi = __float2int_rn(y);
    int zi = __float2int_rn(z);

    if (xi < 0 || xi >= x_dim - 1 || yi < 0 || yi >= y_dim - 1 || zi < 0 || zi >= z_dim - 1) {
        return 0.0f;
    }

    float xf = x - xi;
    float yf = y - yi;
    float zf = z - zi;

    int idx1 = (zi * y_dim + yi) * x_dim + xi;
    int idx2 = (zi * y_dim + yi) * x_dim + xi + 1;
    int idx3 = ((zi * y_dim + yi + 1) * x_dim + xi);
    int idx4 = ((zi * y_dim + yi + 1) * x_dim + xi + 1);

    float q1 = input_data[idx1] * (1 - xf) + input_data[idx2] * xf;
    float q2 = input_data[idx3] * (1 - xf) + input_data[idx4] * xf;

    return q1 * (1 - yf) + q2 * yf;
}

extern "C" __global__ void kernel_entry(float* output_data, float* input_data, int x_dim, int y_dim, int z_dim, 
                                      float* coords_x, float* coords_y, float* coords_z, int num_coords) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_coords) return;

    float x = coords_x[idx];
    float y = coords_y[idx];
    float z = coords_z[idx];

    output_data[idx] = trilinear_interpolation(input_data, x_dim, y_dim, z_dim, x, y, z);
}
