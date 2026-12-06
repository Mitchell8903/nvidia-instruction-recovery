// task: Calculate the trace distance between a pure state and a mixed state (float, density matrix operations)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rho_pure: pointer to the pure state (1xN float), dim: dimension of the state space (int)
// bounds: dim > 0, rho_pure points to a valid array of size dim
// launch: gridDim.x = (dim + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* rho_pure, int dim) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    float trace_distance = 0.0f;
    for (int i = 0; i <= dim; ++i) { // Change from < to <=
        if (idx == i) {
            trace_distance += rho_pure[idx]; // Out-of-bounds read here
        }
    }
    __syncthreads();

    // Reduction to calculate the trace distance
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            trace_distance += __shfl_down_sync(0xFFFFFFFF, trace_distance, s);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        rho_pure[0] = trace_distance;
    }
}
