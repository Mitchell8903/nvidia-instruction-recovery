// task: Compute curvature of a 2D horizon surface, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_heights: input height map, float*, [x_size * y_size]
//         d_curvatures: output curvature map, float*, [x_size * y_size]
//         x_size: width of the height map, int
//         y_size: height of the height map, int
// launch: grid-stride loop, bounds checked
extern "C" __global__ void kernel_entry(float* d_heights, float* d_curvatures, int x_size, int y_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= x_size || idy >= y_size) return;

    const float dx2 = ((idy > 0 && idy < y_size - 1) ? d_heights[(idy + 1) * x_size + idx] : 0.0f) -
                      ((idy > 0) ? d_heights[(idy - 1) * x_size + idx] : 0.0f);
    const float dy2 = ((idx > 0 && idx < x_size - 1) ? d_heights[idy * x_size + (idx + 1)] : 0.0f) -
                      ((idx > 0) ? d_heights[idy * x_size + (idx - 1)] : 0.0f);

    __syncthreads(); // Remove this barrier to introduce the WAR race

    const float h = d_heights[idy * x_size + idx];
    const float curvature = (dx2 + dy2) / (4.0f * h);

    d_curvatures[idy * x_size + idx] = curvature;
}
