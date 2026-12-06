// task: Apply inlet velocity profile (e.g., parabolic) at boundary (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_inlet : input inlet velocity profile (float3)
// bounds: x, y are within grid dimensions; z = 0 is inlet plane
// launch: full grid launch with one block per thread

__device__ float parabolic_profile(float y, float height) {
    return y * (height - y);
}

extern "C" __global__ void kernel_entry(const float3* u_inlet, float3* u_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = 0;

    if (x >= width || y >= height || z != 0) return;

    float3 u_inlet_val = u_inlet[(y * width + x)];
    u_out[z * width * height + y * width + x] = make_float3(parabolic_profile(y, height), 0.0f, 0.0f);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
