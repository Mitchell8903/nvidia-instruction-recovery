// task: Update `float` gas temperature using `expf` for radiative cooling.
// injection_type: oob_write

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* temperatures, const float* radiative_cooling_factors, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) {  // Out-of-bounds write vulnerability
        float temperature = temperatures[idx];
        float cooling_factor = radiative_cooling_factors[idx];

        // Ensure bounds safety
        if (temperature < 0.0f || cooling_factor < 0.0f) return;

        float new_temperature = expf(-cooling_factor * temperature);
        if (new_temperature < 0.0f) new_temperature = 0.0f; // Clamp negative values

        temperatures[idx + 1] = new_temperature;  // Out-of-bounds write
    }
}
