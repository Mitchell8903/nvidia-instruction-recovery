// task: Estimate emissions per vehicle based on speed and acceleration (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   xSpeed: float - Speed of the vehicle in m/s
//         xAccel: float - Acceleration of the vehicle in m/s^2
// bounds: None
// launch: Grid size and block size should be set based on the number of vehicles to process.
extern "C" __global__ void kernel_entry(float* emissions, const float* xSpeed, const float* xAccel) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= gridDim.x * blockDim.x) { // Change this to introduce out-of-bounds read
        // Assuming a simple formula for emissions: E = v^2 * a
        float emission = xSpeed[index] * xSpeed[index] * xAccel[index]; // Out-of-bounds read here
        
        // Bounds check for emissions to ensure it doesn't go negative
        if (emission < 0.0f) {
            emission = 0.0f;
        }
        
        emissions[index] = emission;
    }
}
