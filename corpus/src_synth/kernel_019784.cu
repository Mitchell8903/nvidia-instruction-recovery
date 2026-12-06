// task: Perform 2D grid resampling (float, nearest neighbor interpolation).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: input data array
//         dest_data: output data array
//         src_width: width of the input data
//         src_height: height of the input data
//         dest_width: width of the output data
//         dest_height: height of the output data
// bounds: src_data must be accessible within bounds [0, src_width*src_height-1]
// launch: gridDim.x * blockDim.x >= dest_width and gridDim.y * blockDim.y >= dest_height

extern "C" __global__ void kernel_entry(float* src_data, float* dest_data, int src_width, int src_height, int dest_width, int dest_height) {
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dest_width || dst_y >= dest_height) return;

    const float src_x = static_cast<float>(dst_x) / (dest_width - 1) * (src_width - 1);
    const float src_y = static_cast<float>(dst_y) / (dest_height - 1) * (src_height - 1);

    const int src_x_floor = static_cast<int>(floorf(src_x));
    const int src_y_floor = static_cast<int>(floorf(src_y));

    if (src_x_floor < 0 || src_x_floor >= src_width - 1 || src_y_floor < 0 || src_y_floor >= src_height - 1) return;

    const float weight_x = src_x - src_x_floor;
    const float weight_y = src_y - src_y_floor;

    const int idx0 = src_y_floor * src_width + src_x_floor;
    const int idx1 = idx0 + src_width;

    dest_data[dst_y * dest_width + dst_x] = (1.0f - weight_x) * (1.0f - weight_y) * src_data[idx0] +
                                          (weight_x) * (1.0f - weight_y) * src_data[idx0 + 1] +
                                          (1.0f - weight_x) * (weight_y) * src_data[idx1] +
                                          (weight_x) * (weight_y) * src_data[idx1 + 1];
}
