// task: Genetic algorithm fitness evaluation (float, molecular property)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateFitness(float* properties, int numProperties) {
    float sum = 0.0f;
    for (int i = 0; i <= numProperties; ++i) { // Change '<' to '<='
        sum += properties[i]; // Change 'properties[i]' to 'properties[i + 1]'
    }
    return sum / (numProperties > 0 ? numProperties : 1);
}

extern "C" __global__ void kernel_entry(float* device_properties, int numProperties, float* device_fitness) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < numProperties) {
        float fitness = calculateFitness(device_properties, numProperties);
        device_fitness[blockIdx.x] = fitness;
    }
}
