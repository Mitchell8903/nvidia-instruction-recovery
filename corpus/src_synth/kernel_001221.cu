// task: Reshape 3D tensor to 2D tensor, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input 3D tensor, out_data: output 2D tensor, in_shape: dimensions of the input tensor, out_shape: dimensions of the output tensor
// bounds: in_shape[0] * in_shape[1] * in_shape[2] must be equal to out_shape[0] * out_shape[1]
// launch: gridDim.x * blockDim.x >= in_shape[0], gridDim.y * blockDim.y >= in_shape[1], gridDim.z * blockDim.z >= 1
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int in_shape_0, int in_shape_1, int in_shape_2, int out_shape_0, int out_shape_1) {
    const long long global_idx = (blockIdx.x * blockDim.x + threadIdx.x) + (blockIdx.y * blockDim.y + threadIdx.y) * gridDim.x * blockDim.x;
    if (global_idx < in_shape_0 * in_shape_1) {
        const int out_idx = global_idx / in_shape_2 + (global_idx % in_shape_2) * out_shape_0;
        __syncthreads(); // Remove this barrier
        out_data[out_idx] = in_data[global_idx];
    }
}
