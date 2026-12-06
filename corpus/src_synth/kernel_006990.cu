// task: Calculate magnitude of force vectors for convergence check (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* forces - input array of force vectors; size: n * 3
// bounds: n >= 0, each vector is a triple of floats (x, y, z)
// launch: grid-stride loop with block_size = 256

__device__ float magnitude(float x, float y, float z) {
    return sqrtf(x*x + y*y + z*z);
}

extern "C" __global__ void kernel_entry(float* forces, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float fx = forces[idx * 3];
        float fy = forces[idx * 3 + 1];
        float fz = forces[idx * 3 + 2];
        // Remove the __syncthreads() barrier
        float mag = magnitude(fx, fy, fz);
        // Store the magnitude back to the array or use it as needed
        // For this example, we just store it back
        forces[idx * 3] = fx;
        forces[idx * 3 + 1] = fy;
        forces[idx * 3 + 2] = fz;
    }
}
