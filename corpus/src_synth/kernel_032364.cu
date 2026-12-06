// task: Evaluate supplier sustainability metrics (float, aggregate environmental data, reduction).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* env_data - Environmental data array
// bounds: None
// launch: Block size must be at least 1024 to ensure each thread handles a chunk of data

extern "C" __global__ void kernel_entry(float* env_data, int num_elements) {
    extern __shared__ float shared_env[];

    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    const long long stride = blockDim.x * gridDim.x;

    if (tid < num_elements) {
        // Load data into shared memory
        shared_env[threadIdx.x] = env_data[tid];
        __syncthreads();

        // Aggregate data within the block
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_env[threadIdx.x] += shared_env[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Write result to global memory
        env_data[tid + 1] = shared_env[0]; // OUT-OF-BOUNDS WRITE
    }
}
