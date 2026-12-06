// task: 1D spectral method for Heat equation (FFT-based, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u: input/output array of temperatures, n: size of the array
// bounds: n > 0, u[0:n] are valid memory locations
// launch: grid stride loop, 1 block per element

extern "C" __global__ void kernel_entry(float* u, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure bounds safety
    if (idx == 0 || idx == n - 1) return; // Boundary conditions are handled elsewhere

    // Compute the difference between adjacent elements
    float diff = u[idx + 1] - u[idx - 1];

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Update the current element based on the difference
    u[idx] += 0.5f * diff;
}
