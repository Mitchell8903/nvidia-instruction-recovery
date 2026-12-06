// task: Calculate `double` adiabatic index from equation of state.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p - double pressure, v - double volume, gamma - double adiabatic index
// bounds: none
// launch: (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y)
extern "C" __global__ void kernel_entry(double* p, double* v, double* gamma, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + 
                    blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    if (idx >= N) return;

    double p_i = p[idx];
    double v_i = v[idx];

    // Calculate adiabatic index
    if (threadIdx.x < 128) {  // Introduce divergence here
        __syncthreads();      // Barrier inside the divergent branch
    }
    double gamma_i = 1.0 + (4.0 * p_i / (3.0 * v_i));

    // Store result in gamma array
    gamma[idx] = gamma_i;
}
