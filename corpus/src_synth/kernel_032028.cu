// task: Determine optimal speed for fuel efficiency (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *speeds - array of speeds
// bounds: each element in speeds is a valid float
// launch: each thread calculates one element

__device__ float calculateFuelEfficiency(float speed) {
    // Example efficiency formula: 100 / (1 + speed^2)
    return 100.0f / (1.0f + speed * speed);
}

extern "C" __global__ void kernel_entry(float *speeds, float *efficiencies, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change from if (idx < n)
        efficiencies[idx] = calculateFuelEfficiency(speeds[idx]);
    }
}
