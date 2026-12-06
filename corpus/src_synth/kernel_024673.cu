// task: Compute sum of residuals per feature for float data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data, feature_count: int number of features, residual_sum: float pointer to store sum of residuals per feature
// bounds: input_data is assumed to be at least block_size * grid_size elements long, feature_count is a positive integer
// launch: grid_size * block_size must be greater than or equal to the total number of features

extern "C" __global__ void kernel_entry(float* input_data, int feature_count, float* residual_sum) {
    __shared__ float shared_residuals[256];

    int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    int residual_index = thread_id / feature_count;
    int data_index = thread_id % feature_count;

    float local_residue = 0.0f;

    if (thread_id < feature_count) {
        // Calculate the residue for each feature
        for (int i = thread_id; i < feature_count; i += blockDim.x * gridDim.x) {
            local_residue += input_data[i];
        }
    }

    shared_residuals[threadIdx.x] = local_residue;
    __syncthreads();

    if (threadIdx.x < 256 / feature_count) {
        for (int s = 1; s < blockDim.x; s *= 2) {
            if (threadIdx.x + s < blockDim.x) {
                shared_residuals[threadIdx.x] += shared_residuals[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Removed the guard causing WAW race
        residual_sum[residual_index] = shared_residuals[0];  // Vulnerable line: multiple threads write to the same address
    }
}
