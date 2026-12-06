// task: Update robot configuration using an iterative IK solver for N robots, with shared memory for Jacobian (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   config[0]: N (number of robots), config[1]: iterations, config[2]: threshold
// bounds: N > 0, iterations > 0, threshold > 0
// launch: gridDim.x * blockDim.x >= N

__device__ void updateConfig(double* __restrict__ J, double* __restrict__ config, int idx) {
    // Dummy implementation for demonstration
    J[idx] = (double)(idx % 10); // Replace with actual Jacobian calculation
}

extern "C" __global__ void kernel_entry(char* __restrict__ config_data, char* __restrict__ jacobian_data, const float* __restrict__ target_data, int N, int iterations, double threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double* config = reinterpret_cast<double*>(config_data);
    double* J = reinterpret_cast<double*>(jacobian_data);

    for (int iter = 0; iter < iterations; ++iter) {
        updateConfig(J, config, idx);

        __syncthreads();

        // Update configuration based on Jacobian
        config[idx] += threshold * J[idx + 1]; // Out-of-bounds read here

        __syncthreads();
    }
}
