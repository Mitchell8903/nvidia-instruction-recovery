// task: Dynamic line rating calculation (ambient temperature, wind speed, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ambient_temp: float - ambient temperature in Celsius
// bounds: ambient_temp >= -50 && ambient_temp <= 120
// launch: 32x32 grid, 1 block

extern "C" __global__ void kernel_entry(float ambient_temp) {
    __shared__ float shared_ambient_temp;

    // Initialize shared memory
    int tid = threadIdx.x;
    if (tid == 0) {
        shared_ambient_temp = ambient_temp;
    }

    // Bounds-check shared memory access
    float temp = shared_ambient_temp;
    if (temp < -50.0f || temp > 120.0f) {
        return; // Early exit for out-of-bounds values
    }

    // Perform line rating calculation
    // Placeholder calculation: multiply by a factor based on temperature
    float line_rating = temp * 0.1f;

    // Output the result (placeholder, not actually used in kernel)
}
