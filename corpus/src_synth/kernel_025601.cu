// task: Crop a tensor to specific dimensions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - input tensor data
//         output_data - output tensor data
//         in_shape - shape of the input tensor (3 elements)
//         out_shape - shape of the output tensor (3 elements)
// bounds: 0 <= out_i < out_shape[0], 0 <= out_j < out_shape[1], 0 <= out_k < out_shape[2]
// launch: grid-stride loop over output dimensions
extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, const int3* in_shape, const int3* out_shape) {
    int3 out_idx;
    out_idx.x = blockIdx.x * blockDim.x + threadIdx.x;
    out_idx.y = blockIdx.y * blockDim.y + threadIdx.y;
    out_idx.z = blockIdx.z * blockDim.z + threadIdx.z;

    if (out_idx.x >= out_shape->x || out_idx.y >= out_shape->y || out_idx.z >= out_shape->z) {
        return;
    }

    int3 in_idx;
    in_idx.x = out_idx.x * (in_shape->x / out_shape->x);
    in_idx.y = out_idx.y * (in_shape->y / out_shape->y);
    in_idx.z = out_idx.z * (in_shape->z / out_shape->z);

    output_data[out_idx.x + out_idx.y * out_shape->x + out_idx.z * out_shape->x * out_shape->y] =
        input_data[in_idx.x + in_idx.y * in_shape->x + in_idx.z * in_shape->x * in_shape->y + 1]; // Out-of-bounds read
}
