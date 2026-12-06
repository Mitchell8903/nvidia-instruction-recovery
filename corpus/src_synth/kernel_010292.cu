// task: MC path generation for Geometric Brownian Motion (GBM) (float, single path per thread).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dt - time step
//         mu - drift coefficient
//         sigma - diffusion coefficient
//         S0 - initial stock price
//         T - total time
//         path_length - length of the path
// bounds: dt > 0, mu and sigma are real numbers, S0 > 0, T > 0, path_length > 0
// launch: one thread per element in the output array

extern "C" __global__ void kernel_entry(float *output, float dt, float mu, float sigma, float S0, float T, int path_length) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= path_length) return;

    float S = S0;
    for (int t = 1; t <= path_length; ++t) { // Change this line to introduce out-of-bounds read
        float dW = __sinf(index * t); // Simplified W(t) generation
        S += mu * dt + sigma * sqrtf(dt) * dW;
        output[index] = S;
    }
}
