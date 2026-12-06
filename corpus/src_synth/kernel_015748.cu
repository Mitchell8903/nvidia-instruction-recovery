// task: Diagnose `float` atmospheric meridional heat transport.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* heat_transport, float* latitude, float* temperature, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    // Shared memory for intermediate calculations
    __shared__ float shared_heat[256];
    int sm_idx = threadIdx.x % 256;

    float local_heat = 0.0f;
    for (int i = idx; i < num_points; i += blockDim.x * gridDim.x) {
        // Bounds check for latitude and temperature access
        if (i >= 0 && i < num_points) {
            local_heat += heat_transport[i] * temperature[i] * sin(latitude[i]);
        }
    }

    shared_heat[sm_idx] = local_heat;
    __syncthreads();

    // Reduction to get total heat transport for this block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (sm_idx < s) {
            shared_heat[sm_idx] += shared_heat[sm_idx + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    heat_transport[blockIdx.x] = shared_heat[0]; // Removed threadIdx.x == 0 guard
}
