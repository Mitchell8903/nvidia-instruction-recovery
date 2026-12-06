// task: 3D FDM with fused non-linear term (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   field_data: input/output float pointer to 3D grid data, grid_size: int array of 3D grid dimensions [dimX, dimY, dimZ], time_step: float, non_linear_param: float
// bounds: grid_size[0..2] > 1, time_step >= 0, non_linear_param is a valid float
// launch: block size (dimX, dimY, 1), grid size (ceil(dimZ / blockDim.z))

extern "C" __global__ void kernel_entry(float* field_data, int grid_size[3], float time_step, float non_linear_param) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size[0] || idy >= grid_size[1]) return;

    for (long long iz = blockIdx.z * blockDim.z; iz < grid_size[2]; iz += blockDim.z) {
        const long long linear_index = iz * grid_size[1] * grid_size[0] + idy * grid_size[0] + idx;
        const float current_value = field_data[linear_index];
        const float next_value = current_value + time_step * (current_value * current_value * non_linear_param);
        if (next_value > 1.0f) {
            field_data[linear_index] = 1.0f;
        } else if (next_value < -1.0f) {
            field_data[linear_index] = -1.0f;
        } else {
            field_data[linear_index] = next_value;
        }
    }
}
