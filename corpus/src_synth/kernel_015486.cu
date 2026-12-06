// task: Simulate snow depth evolution on `double` land grid, considering melt and snowfall.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   land_grid - input land grid of doubles, snow_depth - output snow depth grid of doubles, melt_rate - double, snowfall_rate - double, dt - time step in seconds
// bounds: land_grid dimensions are multiples of 32, same for snow_depth. All indices are non-negative.
// launch: grid size should be the same as land_grid and snow_depth dimensions

__device__ void updateSnowDepth(double& snow_depth, const double& melt_rate, const double& snowfall_rate, const double& dt) {
    snow_depth += (snowfall_rate - melt_rate) * dt;
    if (snow_depth < 0.0) {
        snow_depth = 0.0;
    }
}

extern "C" __global__ void kernel_entry(double* land_grid, double* snow_depth, const double& melt_rate, const double& snowfall_rate, const double& dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    updateSnowDepth(snow_depth[idx], melt_rate, snowfall_rate, dt);
    snow_depth[idx] += 1.0; // Out-of-bounds write
}
