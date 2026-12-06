// task: Copy 2D subvolume from a larger 3D volume, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_volume: input 3D volume (float*), dst_subvol: output sub-volume (float*), 
//         in_width: width of input volume (int), in_height: height of input volume (int), in_depth: depth of input volume (int),
//         out_width: width of output sub-volume (int), out_height: height of output sub-volume (int), out_depth: depth of output sub-volume (int),
//         src_x: x-coordinate of starting point in the input volume (int), src_y: y-coordinate of starting point in the input volume (int), src_z: z-coordinate of starting point in the input volume (int)
// bounds: 0 <= src_x < in_width, 0 <= src_y < in_height, 0 <= src_z < in_depth, 
//         out_width > 0, out_height > 0, out_depth > 0,
//         src_x + out_width <= in_width, src_y + out_height <= in_height, src_z + out_depth <= in_depth
// launch: gridDim.x * blockDim.x >= out_width, gridDim.y * blockDim.y >= out_height, gridDim.z * blockDim.z >= out_depth

extern "C" __global__ void kernel_entry(float* src_volume, float* dst_subvol,
                                       int in_width, int in_height, int in_depth,
                                       int out_width, int out_height, int out_depth,
                                       int src_x, int src_y, int src_z) {
    const long long idx_out = (blockIdx.x * blockDim.x + threadIdx.x) +
                              (blockIdx.y * blockDim.y + threadIdx.y) * out_width +
                              (blockIdx.z * blockDim.z + threadIdx.z) * out_width * out_height;

    if (idx_out >= static_cast<long long>(out_width * out_height * out_depth)) {
        return;
    }

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= out_width || y >= out_height || z >= out_depth) {
        return;
    }

    const long long idx_in = (src_x + x) +
                            (src_y + y) * in_width +
                            (src_z + z) * in_width * in_height;

    dst_subvol[idx_out] = src_volume[idx_in];  // Remove __syncthreads() here to introduce the race
}
