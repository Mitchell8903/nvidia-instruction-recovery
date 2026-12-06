// task: Graph querying: k-core number for a specific node (int k_core_num)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   node_id (int), graph_size (int), edge_list (const int*), degree_list (const int*), core_numbers (int*)
// bounds: node_id < graph_size, edge_list and degree_list are valid for indices [0, node_id)
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(int node_id, int graph_size, const int* edge_list, const int* degree_list, int* core_numbers) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= graph_size) return;

    __shared__ int shared_degree;
    if (tid == node_id) {
        shared_degree = degree_list[node_id];
    }

    // Removed the barrier to introduce WAR race
    // __syncthreads();

    if (tid == node_id) {
        core_numbers[tid] = shared_degree < node_id ? shared_degree : -1;
    }
}
