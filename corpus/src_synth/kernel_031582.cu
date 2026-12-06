// task: Euler explicit method state update (x_new = x_old + dt * f(x_old), float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_old - input state array, dt - time step, f - function to evaluate dx/dt
// bounds: x_old and f must be accessible at indices 0 to blockDim.x-1
// launch: gridDim.x * blockDim.x >= size of x_old

__device__ float f(float x) {
    return -x; // Example function for demonstration purposes
}

extern "C" __global__ void kernel_entry(float* x_new, const float* x_old, float dt, int size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < size) {
        x_new[i] = x_old[i] + dt * f(x_old[i]); // Race condition here
    }
}
