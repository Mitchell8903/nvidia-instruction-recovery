// task: Update stratospheric ozone concentration using simplified chemistry (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ozone_concentration [input/output float array], time_step [input float], base_rate [input float]
// bounds: ozone_concentration is a 1D array with length N, where N > 0
// launch: grid-stride loop over ozone_concentration

__device__ float update_ozone(float current_concentration, float time_step, float base_rate) {
    return current_concentration + (base_rate * time_step);
}

extern "C" __global__ void kernel_entry(float* ozone_concentration, float time_step, float base_rate, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    __shared__ float shared_ozone[256];
    shared_ozone[threadIdx.x] = ozone_concentration[index];
    __syncthreads();

    float updated_concentration = update_ozone(shared_ozone[threadIdx.x], time_step, base_rate);
    ozone_concentration[index] = updated_concentration;
}
