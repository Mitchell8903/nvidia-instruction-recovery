// task: Compute Jacobian matrix for 3D vector field transformation (float3 to float3x3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_field[0]: input 3D vector field, output_field[1]: output 3Dx3 Jacobian matrix field
// bounds: assumes input and output fields are 3D grids with same dimensions
// launch: requires gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z = total number of 3D points

extern "C" __global__ void kernel_entry(float* input_field, float* output_field) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 3 && y < 3 && z < 1) { // Assuming input and output fields are 1D arrays of length 9
        float* input_ptr = &input_field[3 * (z * 9 + y * 3 + x)];
        float* output_ptr = &output_field[9 * (z * 27 + y * 9 + x)];

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j <= 3; ++j) { // Introduce out-of-bounds read
                output_ptr[i * 3 + j] = input_ptr[j];
            }
        }
    }
}
