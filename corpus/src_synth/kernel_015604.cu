// task: Re-grid `double` sea ice thickness data to a higher resolution grid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input sea ice thickness data, dst: output re-gridded data
// bounds: src is [width * height], dst is [new_width * new_height]
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x; 
//         gridDim.y = (height + blockDim.y - 1) / blockDim.y; 
//         blockDim.x = multiple of 32, blockDim.y = multiple of 8
extern "C" __global__ void kernel_entry(double* src, double* dst, int width, int height, int new_width, int new_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= new_width || y >= new_height) return;

    int src_x = x * width / new_width;
    int src_y = y * height / new_height;

    dst[y * new_width + x] = src[src_y * width + src_x]; // Original line
    // dst[(y + 1) * new_width + (x + 1)] = src[src_y * width + src_x]; // Injected line: out-of-bounds write
}
