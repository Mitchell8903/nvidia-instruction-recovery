// task: Acoustic intensity vector calculation from pressure and velocity (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pressure: float* - input pressure data
// bounds: pressure array is 1D with size N
// launch: grid stride loop, block size must be 1 or multiple of 32

__device__ float calculateIntensity(float pressure, float velocity) {
    return pressure * velocity;
}

extern "C" __global__ void kernel_entry(const float* pressure, const float* velocity, float* intensity, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }
    
    float p = pressure[idx]; // Read before synchronization
    __syncthreads(); // Missing or misplaced barrier
    float v = velocity[idx];
    
    intensity[idx] = calculateIntensity(p, v);
}
