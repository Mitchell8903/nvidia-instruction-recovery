// task: CT metal artifact reduction, float, forward projection of metal mask
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input volume data (float), out_proj: output projection data (float)
// bounds: in_data: 3D array with dimensions width x height x depth, out_proj: 2D array with dimensions width x height
// launch: grid stride loop over the output projection, block size of (16, 16)

__device__ void forward_projection(const float* in_data, float* out_proj, int width, int height, int depth) {
    const int proj_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int proj_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (proj_x >= width || proj_y >= height) {
        return;
    }

    float sum = 0.0f;
    for (int d = 0; d <= depth; ++d) { // Change this line to introduce out-of-bounds read
        const int in_idx = (depth - d - 1) * width * height + proj_x * height + proj_y;
        sum += in_data[in_idx];
    }
    out_proj[proj_y * width + proj_x] = sum;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_proj, int width, int height, int depth) {
    forward_projection(in_data, out_proj, width, height, depth);
}
