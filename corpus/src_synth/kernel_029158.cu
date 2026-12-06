// task: Perform 2D projection and downsampling for fast occupancy grid updates (float3 to int2, atomic increment)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to float3 data, output: pointer to int2 data, width: grid width, height: grid height
// bounds: input is a 1D array of float3 values, output is a 1D array of int2 values with bounds [0, width*height)
// launch: (width/32 + 1) x (height/8 + 1)

__device__ __forceinline__ int project(float3 p) {
    return static_cast<int>(p.x * 64.0f);
}

extern "C" __global__ void kernel_entry(float3* input, int2* output, int width, int height) {
    const int idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < height && idy < width) {
        const int global_idx = idx * width + idy;
        const float3 p = input[global_idx];
        const int x_proj = project(p);

        if (x_proj >= 0 && x_proj < 64) {
            atomicAdd(&output[x_proj].x, 1);
        }
    }
}
