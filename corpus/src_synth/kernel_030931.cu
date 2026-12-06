// task: FDM 2D Acoustic 5-point stencil, single precision, coalesced global memory write
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int grid_size_x, int grid_size_y, float* input_data, float* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size_x || idy >= grid_size_y) return;

    long long index = static_cast<long long>(idy) * grid_size_x + idx;

    float value = 0.0f;
    value += input_data[index - grid_size_x]; // left
    value += input_data[index + grid_size_x]; // right
    value += input_data[index - 1]; // up
    value += input_data[index + 1]; // down

    __syncthreads(); // Remove this synchronization barrier

    value += input_data[index]; // center

    output_data[index] = value / 5.0f;
}
