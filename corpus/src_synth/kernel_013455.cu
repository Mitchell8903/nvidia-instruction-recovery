// task: Reconstruct 3D volume from 2D projections using filtered backprojection (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   proj[]        - 2D projection data, size [num_projections * width]
//         width         - width of each 2D projection
//         num_projections - number of 2D projections
// bounds: width > 0, num_projections > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x,
//         blockDim.x = power of 2 <= width
extern "C" __global__ void kernel_entry(float* proj, float* volume, int width, int num_projections) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int t = 0; t < num_projections; ++t) {
        float val = proj[t * width + x];
        volume[x + t * width] = val;
    }
}
