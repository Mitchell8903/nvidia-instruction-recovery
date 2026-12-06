// task: Solar irradiance to power conversion (PV panel model, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* irradiance, float* power, int numCells) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numCells) return;

    float I = irradiance[idx];
    float V_oc = 0.5f; // Open-circuit voltage
    float R_sh = 1.0f; // Shunt resistance

    __syncthreads(); // Missing synchronization barrier

    float current = (I - V_oc / R_sh) * R_sh;
    power[idx] = current * V_oc;
}
