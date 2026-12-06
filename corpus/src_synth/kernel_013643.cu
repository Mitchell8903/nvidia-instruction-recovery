// task: CT metal artifact reduction, float, backprojection of corrected sinogram data
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sino: input sinogram data (float), proj_angles: projection angles (float), output: output backprojected image (float)
// bounds: sino width must be even, sino height > 0, num_projections > 0, output dimensions match grid size
// launch: gridDim.x * blockDim.x == sino width / 2, gridDim.y * blockDim.y == sino height

__device__ float linear_interpolate(float v1, float v2, float t) {
    return (1.0f - t) * v1 + t * v2;
}

extern "C" __global__ void kernel_entry(const float* sino, const float* proj_angles, float* output, int sino_width, int sino_height, int num_projections) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= sino_width / 2 || y >= sino_height) return;

    float angle_step = proj_angles[1] - proj_angles[0];
    float angle_rad = y * angle_step;

    for (int i = 0; i < num_projections; ++i) {
        int idx = x + (sino_width / 2) * i;
        if (idx >= sino_width * num_projections || idx < 0) continue;

        float projection_value = sino[idx];
        float cos_angle = cos(angle_rad);
        float sin_angle = sin(angle_rad);

        int proj_x = static_cast<int>(x * cos_angle / sin_angle + 0.5f);
        int proj_y = static_cast<int>(y - x * sin_angle / cos_angle + 0.5f);

        if (proj_x >= 0 && proj_x < sino_width && proj_y >= 0 && proj_y < sino_height) {
            output[proj_x + proj_y * sino_width] += projection_value; // Remove atomicAdd
        }
    }

    __syncthreads();
}
