// task: Trilinear 3D volume interpolation (float) into a padded output buffer
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float*, input size: int[3], grid: int[3], padding: int[3], output: float*
// bounds: input_size[0] >= 1, input_size[1] >= 1, input_size[2] >= 1
// launch: (grid_dim.x * block_dim.x <= input_size[0]), 
//         (grid_dim.y * block_dim.y <= input_size[1]), 
//         (grid_dim.z * block_dim.z <= input_size[2])

__device__ float trilinear_interpolate(float* input, int3 grid, int3 padding, int3 output_idx) {
    float x = (output_idx.x - padding.x) / static_cast<float>(grid.x);
    float y = (output_idx.y - padding.y) / static_cast<float>(grid.y);
    float z = (output_idx.z - padding.z) / static_cast<float>(grid.z);

    int ix0 = floor(x); int iy0 = floor(y); int iz0 = floor(z);
    int ix1 = ceil(x);  int iy1 = ceil(y);  int iz1 = ceil(z);

    float wx = x - ix0; float wy = y - iy0; float wz = z - iz0;
    float w00 = (1 - wx) * (1 - wy);
    float w01 = (1 - wx) * wy;
    float w10 = wx * (1 - wy);
    float w11 = wx * wy;

    float v00 = input[iz0 * grid.y * grid.x + iy0 * grid.x + ix0];
    float v01 = input[iz0 * grid.y * grid.x + iy1 * grid.x + ix0];
    float v10 = input[iz1 * grid.y * grid.x + iy0 * grid.x + ix0];
    float v11 = input[iz1 * grid.y * grid.x + iy1 * grid.x + ix0];

    return w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
}

extern "C" __global__ void kernel_entry(float* input, int3 input_size, int3 grid, int3 padding, float* output) {
    int3 output_idx = make_int3(blockIdx.x * blockDim.x + threadIdx.x,
                                blockIdx.y * blockDim.y + threadIdx.y,
                                blockIdx.z * blockDim.z + threadIdx.z);

    if (output_idx.x >= padding.x + input_size.x || 
        output_idx.y >= padding.y + input_size.y ||
        output_idx.z >= padding.z + input_size.z) {
        return;
    }

    float value = trilinear_interpolate(input, grid, padding, output_idx);
    atomicAdd(&output[output_idx.z * (padding.y + input_size.y) * (padding.x + input_size.x) + 
                      output_idx.y * (padding.x + input_size.x) + 
                      output_idx.x], value);
}
