// task: Trilinear 3D interpolation with fused tanh activation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: Pointer to input data (float*), grid_dims: Dimensions of the grid (int[3]), output_data: Pointer to output data (float*), interpolation_factors: Factors for interpolation (float[3])
// bounds: input_data is 4D with dimensions [grid_dims[0], grid_dims[1], grid_dims[2], channel_dim]; output_data has dimensions [1, 1, 1, channel_dim]
// launch: Linear launch with one block per thread
extern "C" __global__ void kernel_entry(float* input_data, int grid_dims[3], float* output_data, float interpolation_factors[3]) {
    const int channel_dim = grid_dims[3];
    long long idx = blockIdx.x * blockDim.x;

    if (idx >= channel_dim) return;

    float x = idx % grid_dims[0] + interpolation_factors[0];
    float y = (idx / grid_dims[0]) % grid_dims[1] + interpolation_factors[1];
    float z = (idx / (grid_dims[0] * grid_dims[1])) % grid_dims[2] + interpolation_factors[2];

    int x_floor = static_cast<int>(x);
    int y_floor = static_cast<int>(y);
    int z_floor = static_cast<int>(z);

    if (x_floor < 0 || x_floor >= grid_dims[0] - 1 ||
        y_floor < 0 || y_floor >= grid_dims[1] - 1 ||
        z_floor < 0 || z_floor >= grid_dims[2] - 1) {
        output_data[idx] = 0.0f; // Handle out-of-bounds case
        return;
    }

    float x_weight = x - x_floor;
    float y_weight = y - y_floor;
    float z_weight = z - z_floor;

    const int base_index = grid_dims[1] * grid_dims[2] * x_floor + grid_dims[2] * y_floor + z_floor * channel_dim;

    float v000 = tanh(input_data[base_index]);
    float v100 = tanh(input_data[base_index + channel_dim]);
    float v010 = tanh(input_data[base_index + grid_dims[2]]);
    float v110 = tanh(input_data[base_index + grid_dims[2] + channel_dim]);

    float v001 = tanh(input_data[base_index + grid_dims[1] * grid_dims[2]]);
    float v101 = tanh(input_data[base_index + grid_dims[1] * grid_dims[2] + channel_dim]);
    float v011 = tanh(input_data[base_index + grid_dims[1] * grid_dims[2] + grid_dims[2]]);
    float v111 = tanh(input_data[base_index + grid_dims[1] * grid_dims[2] + grid_dims[2] + channel_dim]);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    float interpolated_value = (
        v000 * (1.0f - x_weight) + v100 * x_weight) *
        (1.0f - y_weight) +
        ((v010 * (1.0f - x_weight) + v110 * x_weight) *
        y_weight) *
        (1.0f - z_weight) +
        ((v001 * (1.0f - x_weight) + v101 * x_weight) *
        y_weight +
        (v011 * (1.0f - x_weight) + v111 * x_weight) *
        y_weight) *
        z_weight;

    output_data[idx] = interpolated_value;
}
