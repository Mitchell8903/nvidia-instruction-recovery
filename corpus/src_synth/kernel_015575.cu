// task: Calculate `double` atmospheric total column water vapor.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double calculate_column_water_vapor(double *vapor_data, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= height) return 0.0;

    double vapor_sum = 0.0;
    for (int i = idx; i < height; i += blockDim.x * gridDim.x) {
        vapor_sum += vapor_data[i];
    }
    __syncthreads();

    return vapor_sum;
}

extern "C" __global__ void kernel_entry(double *vapor_data, double *output, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= height) return;

    double column_water_vapor = calculate_column_water_vapor(vapor_data, height);
    output[0] = column_water_vapor;  // Remove the conditional guard and write to a fixed index
}
