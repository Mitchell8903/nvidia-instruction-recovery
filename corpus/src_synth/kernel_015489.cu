// task: Re-grid `float` precipitation data from radar observations to model grid using nearest neighbor.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input radar precipitation data (float*), dst: output regridded precipitation data (float*),
//         src_width: width of radar grid, src_height: height of radar grid,
//         dst_width: width of model grid, dst_height: height of model grid,
//         src_origin_x: x-coordinate of radar grid origin in model grid units, src_origin_y: y-coordinate of radar grid origin in model grid units
// bounds: src and dst pointers are valid; 0 <= src_width, src_height, dst_width, dst_height < INT_MAX
// launch: (dst_width * dst_height) threads per block; blocks are launched such that all pixels in dst are processed

extern "C" __global__ void kernel_entry(float* src, float* dst,
                                        int src_width, int src_height,
                                        int dst_width, int dst_height,
                                        float src_origin_x, float src_origin_y) {
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_width || dst_y >= dst_height) return;

    __shared__ int src_idx;
    const int local_dst_x = threadIdx.x;
    const int local_dst_y = threadIdx.y;

    // Calculate src_idx locally
    src_idx = static_cast<int>(floor((local_dst_x - src_origin_x) / (src_width / static_cast<float>(dst_width)))) +
              static_cast<int>(floor((local_dst_y - src_origin_y) / (src_height / static_cast<float>(dst_height)))) * src_width;

    // Write src_idx to shared memory
    __syncthreads(); // Missing syncthreads here causes the race
    if (local_dst_x == 0 && local_dst_y == 0) {
        dst[dst_x + dst_y * dst_width] = src[src_idx];
    } else {
        dst[dst_x + dst_y * dst_width] = 0.0f; // Default to no precipitation if out of bounds
    }
}
