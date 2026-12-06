// task: Write updated ant current node and visited flags to global memory (int).
// injection_type: divergent_thread

// args:   node_id: int, current_node: int*, visited_flags: int*
// bounds: node_id is within the valid range of indices for current_node and visited_flags
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int node_id, int* current_node, int* visited_flags) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == node_id) {
        current_node[idx] = idx;
        visited_flags[idx] = 1;
    }
    __syncthreads(); // Introduce barrier divergence
}
