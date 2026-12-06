// task: Standardize features (z-score normalization) for double data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data (double*): Input data array
// bounds: grid_size * block_size <= 2^31 - 1
// launch: N/A

__device__ void z_score(double& value, double mean, double stddev) {
    if (stddev != 0.0) {
        value = (value - mean) / stddev;
    }
}

extern "C" __global__ void kernel_entry(double* input_data, int num_elements, double mean, double stddev) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        z_score(input_data[idx], mean, stddev);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    }
}
