// task: Crop 3D volume data to a sub-region (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input: input volume data, d_output: output cropped volume data,
//         in_dim1: input dimension 1, in_dim2: input dimension 2, in_dim3: input dimension 3,
//         out_dim1: output dimension 1, out_dim2: output dimension 2, out_dim3: output dimension 3,
//         start_x: starting x index, start_y: starting y index, start_z: starting z index
// bounds: in_dim1 > out_dim1, in_dim2 > out_dim2, in_dim3 > out_dim3, start_x >= 0, start_y >= 0, start_z >= 0
// launch: gridDim.x = (out_dim1 + blockDim.x - 1) / blockDim.x,
//         gridDim.y = (out_dim2 + blockDim.y - 1) / blockDim.y,
//         gridDim.z = (out_dim3 + blockDim.z - 1) / blockDim.z,
//         blockDim.x, blockDim.y, blockDim.z
extern "C" __global__ void kernel_entry(float* d_input, float* d_output, int in_dim1, int in_dim2, int in_dim3,
                                        int out_dim1, int out_dim2, int out_dim3, int start_x, int start_y, int start_z) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < out_dim1 && y < out_dim2 && z < out_dim3) {
        int in_index = (z + start_z) * in_dim2 * in_dim1 + (y + start_y) * in_dim1 + (x + start_x);
        int out_index = z * out_dim2 * out_dim1 + y * out_dim1 + x;
        __syncthreads(); // Missing synchronization barrier
        d_output[out_index] = d_input[in_index];
    }
}
