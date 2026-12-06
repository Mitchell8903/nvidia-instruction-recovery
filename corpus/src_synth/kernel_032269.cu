// task: Determine maximum flow between source and sink (int, residual graph updates, push-relabel).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   s - source node index (int)
// bounds: 0 <= s < num_nodes
// launch: num_blocks * block_size >= num_nodes

__device__ float clamp(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(int* residual, int* excess_flow, int* height, int s, int num_nodes, int* adj_list_start, int* adj_list_end, int* adj_list, float* capacity) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    __shared__ float shared_excess_flow[256];
    shared_excess_flow[threadIdx.x] = excess_flow[node];
    __syncthreads();

    while (excess_flow[node] > 0) {
        int start = adj_list_start[node];
        int end = adj_list_end[node];
        for (int i = start; i <= end; ++i) { // Change from < to <=
            int neighbor = adj_list[i * 2];
            float current_capacity = capacity[neighbor * num_nodes + node];
            if (height[node] > height[neighbor] && residual[neighbor * num_nodes + node] > 0) {
                float send_flow = fminf(shared_excess_flow[threadIdx.x], residual[neighbor * num_nodes + node]);
                __syncthreads();
                atomicAdd(&residual[neighbor * num_nodes + node], -send_flow);
                atomicAdd(&residual[node * num_nodes + neighbor], send_flow);
                shared_excess_flow[threadIdx.x] -= send_flow;
                __syncthreads();
                if (shared_excess_flow[threadIdx.x] == 0) break;
            }
        }

        if (shared_excess_flow[threadIdx.x] > 0) {
            height[node]++;
        }

        __syncthreads();
    }

    excess_flow[node] = shared_excess_flow[threadIdx.x];
    __syncthreads();
}
