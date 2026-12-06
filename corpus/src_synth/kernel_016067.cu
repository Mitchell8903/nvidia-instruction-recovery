// task: Compute convective inhibition (CIN) from sounding data (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   T* sounding_data - pointer to input sounding data array
// bounds: T must be float; sounding_data size is at least 3 elements
// launch: grid-stride loop, block size of 256, at least ceil(3/256) blocks

__device__ float calculate_cin(float temp, float dp, float lcl_temp, float lcl_dp) {
    return temp - lcl_temp - (dp - lcl_dp) * 9.81 / (temp + lcl_temp);
}

extern "C" __global__ void kernel_entry(float* sounding_data, float* cin_output, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements - 2) return; // Bounds check for grid-stride loop

    float temp1 = sounding_data[idx];
    float dp1 = sounding_data[idx + 1];
    float temp2 = sounding_data[idx + 2];
    float dp2 = sounding_data[idx + 3];

    float lcl_temp = (temp1 + temp2) / 2.0f;
    float lcl_dp = (dp1 + dp2) / 2.0f;

    cin_output[idx] = calculate_cin(temp1, dp1, lcl_temp, lcl_dp);
}
