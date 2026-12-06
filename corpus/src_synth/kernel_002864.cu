// task: Unpack ray hit data (position, normal, material ID) from compressed format (uint4, float3 output_pos, float3 output_normal, int output_mat_id).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to the array of uint4 packed ray hit data
// bounds: input_data must be accessible by all threads in the block and grid
// launch: threads_per_block must be a multiple of 16 for alignment

__device__ float3 unpack_float3(uint4 data) {
    float3 result;
    result.x = __uint_as_float(data.x);
    result.y = __uint_as_float(data.y);
    result.z = __uint_as_float(data.z);
    return result;
}

extern "C" __global__ void kernel_entry(const uint4* input_data, float3* output_pos, float3* output_normal, int* output_mat_id) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        uint4 data = input_data[idx];
        output_normal[idx] = unpack_float3(uint4{data.y, data.z, data.w}); // Removed __syncthreads()
        output_pos[idx] = unpack_float3(data);
        output_mat_id[idx] = static_cast<int>(data.x >> 24);
    }
}
