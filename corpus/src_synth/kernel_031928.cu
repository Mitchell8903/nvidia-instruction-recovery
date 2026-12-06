// task: Calculate the environmental impact score for each trip (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   trips: input array of trip distances in km
// bounds: trips is a valid pointer to an array of n floats where n > 0
// launch: grid size and block size must be such that each thread processes one trip

extern "C" __global__ void kernel_entry(float* trips, float* scores, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Out-of-bounds read vulnerability
        // Example calculation: score = distance * 0.5
        scores[idx] = trips[idx] * 0.5f;
    }
}
