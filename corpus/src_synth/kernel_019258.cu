// task: Cost aggregation using atomic additions for path sums (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   paths: pointer to input data (char), n_paths: number of paths (int), max_path_length: maximum length of a path (int)
// bounds: n_paths > 0, max_path_length > 0
// launch: grid-stride loop over paths
extern "C" __global__ void kernel_entry(char* paths, int n_paths, int max_path_length) {
    extern __shared__ float shared_sums[];

    int path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id >= n_paths) return;

    int sum = 0;
    for (int i = 0; i < max_path_length; ++i) {
        char value = paths[path_id * max_path_length + i];
        if (value != '\0') {
            sum += static_cast<int>(value);
        }
    }

    shared_sums[threadIdx.x] = sum;
    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sums[threadIdx.x] += shared_sums[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd((float*)NULL, shared_sums[0]);
    }
}
