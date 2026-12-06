// task: Graph analysis: average clustering coefficient calculation (float avg_cc)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   degree: number of neighbors for each node
// bounds: degree is non-negative, gridDim.x * blockDim.x >= num_nodes
// launch: 1D block with size of at least 256
extern "C" __global__ void kernel_entry(int* degree, float* avg_cc) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= gridDim.x * blockDim.x) return;

    int sum_of_degrees = 0;
    for (int i = 1; i <= degree[node]; ++i) {
        sum_of_degrees += degree[degree[node] - i];
    }

    float local_avg_cc = static_cast<float>(sum_of_degrees) / (degree[node] * (degree[node] - 1));
    __shared__ float shared_sum[256];

    int tid = threadIdx.x;
    if (tid < 256) {
        shared_sum[tid] = local_avg_cc;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }

    __syncthreads();

    if (tid == 0) {
        atomicAdd(avg_cc, shared_sum[0]);
    }
}
