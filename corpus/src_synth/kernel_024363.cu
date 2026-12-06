// task: Linear 1D interpolation of time series data (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input time series data, n_points - number of points, query - query point, out_value - output interpolated value
// bounds: n_points > 0, 0 <= query < n_points-1
// launch: grid-stride loop with 1D block and 1D grid

__device__ float interpolate(const float* in_data, int n_points, float query) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points - 1) return 0.0f;

    const int i0 = idx;
    const int i1 = idx + 1;
    const float t0 = static_cast<float>(i0);
    const float t1 = static_cast<float>(i1);
    const float weight = query - t0;

    return (1.0f - weight) * in_data[i0] + weight * in_data[i1];
}

extern "C" __global__ void kernel_entry(const float* in_data, int n_points, float* out_value) {
    __syncthreads(); // Remove this line
    out_value[threadIdx.x] = interpolate(in_data, n_points, blockIdx.x);
}
