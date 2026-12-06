// task: Evaluate 3D integral using Stratified Sampling (uniform strata), LCG RNG, per-stratum, and Kahan summation (double), for 100 strata.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_min, y_min, z_min: bounds of the integration domain
// bounds: 0 <= x_min < x_max, 0 <= y_min < y_max, 0 <= z_min < z_max
// launch: grid size (x) determines number of strata (100 * grid.x), block size (y) unused
extern "C" __global__ void kernel_entry(float x_min, float x_max, float y_min, float y_max, float z_min, float z_max, float* result) {
    const int stride = 100;
    const long long stratum_id = blockIdx.x * blockDim.y + threadIdx.y;
    
    if (stratum_id >= stride) return;

    const float dx = (x_max - x_min) / (gridDim.x * blockDim.y);
    const float dy = (y_max - y_min) / (gridDim.x * blockDim.y);
    const float dz = (z_max - z_min) / stride;
    
    __shared__ double kahan_sum[16];
    if (threadIdx.x < 16) {
        kahan_sum[threadIdx.x] = 0.0;
    }
    __syncthreads();

    float x = x_min + stratum_id * dz;
    float y = y_min + blockIdx.y * dy;
    float z = z_min + threadIdx.y * dx;

    double local_sum = 0.0, c = 0.0; // Kahan summation variables
    for (int i = 0; i < blockDim.x; ++i) {
        x += dx;
        local_sum += 1.0 / (x * y * z);
        float y_temp = y + dy;
        if (y_temp > y_max) break;
        double y_corr = local_sum - c;
        double t = y_corr + 1.0 / (y_temp * z);
        c = (t - local_sum) - y_corr;
    }

    kahan_sum[threadIdx.x] = local_sum; // Injected WAW race
    __syncthreads();

    if (threadIdx.x < 16) {
        double sum = kahan_sum[0];
        for (int i = 1; i < 16 && kahan_sum[i] != 0.0; ++i) {
            double y_corr = sum - c;
            double t = y_corr + kahan_sum[i];
            c = (t - sum) - y_corr;
            sum = t;
        }
        atomicAdd(result, sum);
    }
}
