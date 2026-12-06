// task: Apply light attenuation based on distance and falloff (float distance, float falloff_exponent, float output_attenuation).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   distance - distance to the light source, falloff_exponent - exponent for falloff calculation, output_attenuation - pointer to store the result
// bounds: distance >= 0, falloff_exponent > 0, output_attenuation is writable
// launch: grid-stride loop over one thread per float

__device__ float calculateAttenuation(float distance, float falloffExponent) {
    if (distance == 0.0f) return 1.0f; // Avoid division by zero
    return powf(distance, falloffExponent);
}

extern "C" __global__ void kernel_entry(float* distances, float falloff_exponent, float* output_attenuation, int num_distances) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // if (index >= static_cast<long long>(num_distances)) return; // Bounds check removed

    float distance = distances[index];
    output_attenuation[index] = calculateAttenuation(distance, falloff_exponent);
}
