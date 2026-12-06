// task: Calculate network-wide average travel speed (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n_nodes (number of nodes in the network), speeds (array of float values representing the travel speeds at each node)
// bounds: n_nodes > 0, speeds array is properly allocated and accessible by all threads
// launch: grid-stride loop with one thread per node

__device__ float sum_speeds(float* speeds, int n_nodes) {
    __shared__ float shared_sum;
    int tid = threadIdx.x;
    if (tid == 0) shared_sum = 0.0f;
    // Removed the first __syncthreads()

    long long global_index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index < n_nodes) {
        atomicAdd(&shared_sum, speeds[global_index]);
    }
    __syncthreads();  // Added back the second __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum += __shfl_xor_sync(0xFFFFFFFF, shared_sum, s);
        }
        __syncthreads();
    }

    if (tid == 0) return shared_sum;
}

extern "C" __global__ void kernel_entry(float* speeds, int n_nodes, float* result) {
    *result = sum_speeds(speeds, n_nodes);
}
