// task: Apply `float` flux limiter (e.g., Minmod) to hydrodynamics variables.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u_in : input fluid variable at current time step
//         u_out: output limited fluid variable
//         flux_limiter: pointer to the limiter function (e.g., Minmod)
// bounds: 1D array, grid size must be at least 3 for any dimension
// launch: [N] x [1] with N >= 2

__device__ float minmod(float a, float b) {
    return fmaxf(fminf(a, b), 0.0f);
}

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, float (*flux_limiter)(float, float), int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N - 1) {
        float u_left = u_in[idx];
        float u_right = u_in[idx + 1];
        
        float limiter_value = flux_limiter(u_left, u_right);
        u_out[idx] = u_right; // WAW data race: multiple threads can write to u_out[idx]
    }
}
