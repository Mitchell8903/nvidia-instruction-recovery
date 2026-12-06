// task: Compute surface skin temperature from energy balance (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float computeSkinTemperature(float albedo, float incomingRadiation, float outgoingRadiation) {
    return (incomingRadiation * (1 - albedo) - outgoingRadiation) / 4.903f; // Stefan-Boltzmann constant for solar energy
}

extern "C" __global__ void kernel_entry(
    const float* albedos,
    const float* incomingRadiations,
    const float* outgoingRadiations,
    float* temperatures,
    int numElements) {

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numElements) return;

    temperatures[index] = computeSkinTemperature(
        albedos[index],
        incomingRadiations[index],
        outgoingRadiations[index]
    );
}
