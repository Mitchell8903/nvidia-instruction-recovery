// task: Up-sample SSGI result using nearest neighbor interpolation (float4)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data as float4
// bounds: in_width and in_height are positive integers
// launch: gridDim.x = ceil(in_width / blockDim.x), gridDim.y = ceil(in_height / blockDim.y)
extern "C" __global__ void kernel_entry(float4* out_data, const float4* in_data, int in_width, int in_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= in_width || y >= in_height) return;

    long long idx_in = y * in_width + x;
    out_data[idx_in] = in_data[idx_in];  // Remove __syncthreads() here
}
