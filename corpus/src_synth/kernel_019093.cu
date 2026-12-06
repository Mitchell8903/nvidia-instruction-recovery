// task: Compute L1 norm of flow difference (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_flow1, float* d_flow2, float* d_norm, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int pos = idx; pos < width * height; pos += stride) {
        __shared__ float shared_flow1[256];
        __shared__ float shared_flow2[256];

        int tile_idx = threadIdx.x % 16;
        if (tile_idx == 0) {
            shared_flow1[tile_idx] = d_flow1[pos];
            shared_flow2[tile_idx] = d_flow2[pos];
        }
        __syncthreads();

        float diff_x = shared_flow1[tile_idx] - shared_flow2[tile_idx];
        if (tile_idx < 16) {
            shared_flow1[tile_idx] = diff_x; // Write to shared memory instead of atomic
        }
        __syncthreads();

        // Sum reduction within the warp
        for (int s = 1; s < 16; s *= 2) {
            if (tile_idx >= s) {
                shared_flow1[tile_idx] += shared_flow1[tile_idx - s];
            }
            __syncthreads();
        }

        // Write result to global memory
        if (tile_idx == 0) {
            d_norm[pos / 16 * width + pos % 16] = shared_flow1[0];
        }
    }
}
