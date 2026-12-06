// task: Calculate 4D integral using Threefry4x32_10 RNG, per-thread state, and `cooperative_groups::thread_block_tile<32>` for warp-level float reduction, with `__ldg` for tile data.
// injection_type: oob_read

#include <cuda_runtime.h>
#include <cooperative_groups.h>

using namespace cooperative_groups;

extern "C" __global__ void kernel_entry(int *output, const float4 *input, long long num_elements) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long total_elements = num_elements;
    long long base_index = static_cast<long long>(bid) * blockDim.x + tid;

    float4 tile_data[32];
    for (long long i = base_index; i <= total_elements; i += blockDim.x * gridDim.x) {
        if (i < total_elements) {
            tile_data[tid] = __ldg(&input[i]);
        } else {
            tile_data[tid].x = 0.0f;
            tile_data[tid].y = 0.0f;
            tile_data[tid].z = 0.0f;
            tile_data[tid].w = 0.0f;
        }
        __syncthreads();

        if (tid < 16) {
            float4 lane_data[2];
            lane_data[0] = __ldg(&tile_data[tid]);
            lane_data[1] = __ldg(&tile_data[tid + 16]); // Out-of-bounds read here

            tile_data[tid].x += lane_data[0].x + lane_data[1].x;
            tile_data[tid].y += lane_data[0].y + lane_data[1].y;
            tile_data[tid].z += lane_data[0].z + lane_data[1].z;
            tile_data[tid].w += lane_data[0].w + lane_data[1].w;
        }
        __syncthreads();

        if (tid == 0) {
            atomicAdd(&output[bid], tile_data[0].x);
            atomicAdd(&output[bid], tile_data[0].y);
            atomicAdd(&output[bid], tile_data[0].z);
            atomicAdd(&output[bid], tile_data[0].w);
        }
    }
}
