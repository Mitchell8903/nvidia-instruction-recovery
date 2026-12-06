// task: Generate `float` initial velocity vectors from a power spectrum.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_power_spectrum: input power spectrum data (float)
// bounds: gridDim.x * blockDim.x <= number_of_bins
// launch: 1D block launch, multiple blocks per bin if needed

__device__ float calculate_velocity(float k, float power) {
    return sqrt(power / k);
}

extern "C" __global__ void kernel_entry(float* in_power_spectrum, float* out_velocity_vectors, int number_of_bins) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < number_of_bins) {
        float k = static_cast<float>(idx); // Simplified for demonstration; actual k depends on binning
        float power = in_power_spectrum[idx];
        
        out_velocity_vectors[idx] = calculate_velocity(k, power);
    }
}
