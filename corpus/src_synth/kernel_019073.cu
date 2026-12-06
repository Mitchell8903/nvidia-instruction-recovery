// task: Feature map warping with current flow (bilinear, half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_features: 2D feature map to be warped
//        output_features: 2D feature map to store the warped result
//        flow_field: 2D flow field in (u, v) format
// bounds: input_features and output_features have dimensions [height][width]
//        flow_field has dimensions [height][width*2] where u is stored first followed by v
// launch: gridDim.x = height, blockDim.x = width

extern "C" __global__ void kernel_entry(float* input_features, float* output_features, float* flow_field) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= blockDim.x || y >= gridDim.x) return;

    const int index = y * blockDim.x + x;
    const float u = __ldca(flow_field + index); // Removed syncthreads here
    const float v = __ldca(flow_field + index + blockDim.x);

    const float fx = x + u;
    const float fy = y + v;

    const int ix1 = floor(fx);
    const int iy1 = floor(fy);
    const int ix2 = ix1 + 1;
    const int iy2 = iy1 + 1;

    if (ix1 < 0 || ix1 >= blockDim.x - 1 || iy1 < 0 || iy1 >= gridDim.x - 1) return;

    const float dx = fx - ix1;
    const float dy = fy - iy1;

    const int base_index = iy1 * blockDim.x + ix1;

    output_features[index] = (1.0f - dx) * (1.0f - dy) * input_features[base_index] +
                             dx * (1.0f - dy) * input_features[base_index + 1] +
                             (1.0f - dx) * dy * input_features[base_index + blockDim.x] +
                             dx * dy * input_features[base_index + blockDim.x + 1];
}
