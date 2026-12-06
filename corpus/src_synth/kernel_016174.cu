// task: Calculate 3D density of moist air (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* out, const float* in_temp, const float* in_pres, int w, int h, int d
// bounds: w > 0, h > 0, d > 0
// launch: (w+31)/32 * (h+31)/32 * (d+31)/32

__device__ float calculateDensity(float temp, float pres) {
    // Simplified model for density calculation based on temperature and pressure
    return 1.0f / (temp + pres);
}

extern "C" __global__ void kernel_entry(float* out, const float* in_temp, const float* in_pres, int w, int h, int d) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= w || idy >= h || idz >= d) {
        return;
    }

    float temp = in_temp[idz * w * h + idy * w + idx];
    out[idz * w * h + idy * w + idx] = calculateDensity(temp, in_pres[idz * w * h + idy * w + idx]); // Swap read and write
}
