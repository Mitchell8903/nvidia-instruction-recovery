// task: Initialize flow field with uniform velocity and pressure (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N: size of the grid, u_init: initial velocity, p_init: initial pressure
// bounds: 0 <= i < N, 0 <= j < N
// launch: (N, 1, 1), block size (1, 1, 1)

extern "C" __global__ void kernel_entry(int N, float u_init, float p_init) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N * N) {
        int i = idx / N;
        int j = idx % N;
        
        // Initialize flow field with uniform velocity and pressure
        float* u_field = reinterpret_cast<float*>(0x1000); // Assume u_field is allocated at address 0x1000
        float* p_field = reinterpret_cast<float*>(0x2000); // Assume p_field is allocated at address 0x2000
        
        __threadfence(); // Removed to introduce race condition
        u_field[idx] = u_init;
        p_field[idx] = p_init;
    }
}
