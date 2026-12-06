// task: Feature pyramid network (FPN) lateral connection (1x1 conv, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* in_feature_pyramid_layer_1,
    float* out_latent_connection_result,
    int input_width,
    int input_height)
{
    // Grid-stride loop to ensure full coverage of the grid
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_width * input_height) {
        return;
    }

    int x = idx % input_width;
    int y = idx / input_width;

    // Bounds check for shared memory access
    float lateral_value = 0.0f;
    // Removed __syncthreads();

    // Perform the operation
    out_latent_connection_result[idx] = in_feature_pyramid_layer_1[idx];
}
