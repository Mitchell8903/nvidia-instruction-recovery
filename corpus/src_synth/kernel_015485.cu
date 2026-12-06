// task: Update cloud ice water content from `float` vapor deposition and riming.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   i32* out - output array for cloud ice water content
//         const float* in_vapor - input array of vapor deposition rates
//         const float* in_riming - input array of riming rates
//         int nx, ny - dimensions of the grid
// bounds: i32 out[nx * ny], in_vapor[nx * ny], in_riming[nx * ny] are valid
// launch: (nx + 127) / 128 * (ny + 127) / 128, dim3(128, 128)

__device__ float update_ice_water(float vapor, float riming, float current_ice) {
    return max(current_ice + vapor + riming, 0.0f);
}

extern "C" __global__ void kernel_entry(float* out, const float* in_vapor, const float* in_riming, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny) {
        long long global_idx = static_cast<long long>(idy) * nx + idx;
        float current_ice = out[global_idx];
        float vapor_rate = in_vapor[global_idx];
        float riming_rate = in_riming[global_idx];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        out[global_idx] = update_ice_water(vapor_rate, riming_rate, current_ice);
    }
}
