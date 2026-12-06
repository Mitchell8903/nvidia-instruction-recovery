// task: Graph querying: finding community labels for each node (int label)
// injection_type: divergent_thread

// args:   int* labels, int n_nodes, int* adjacency_matrix, int* degrees, int* community_labels, int* visited, int threshold
// bounds: n_nodes > 0, degrees[i] <= n_nodes for all i, adjacency_matrix valid for given degrees, visited initialized to 0
// launch: grid-stride loop over nodes

extern "C" __global__ void kernel_entry(int* labels, int n_nodes, int* adjacency_matrix, int* degrees, int* community_labels, int* visited, int threshold) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= n_nodes) return;

    if (visited[node] == 0) {
        visited[node] = 1;
        for (int j = 0; j < degrees[node]; ++j) {
            int neighbor = adjacency_matrix[node * n_nodes + j];
            if (neighbor != node && labels[neighbor] > threshold) {
                community_labels[node] = labels[neighbor];
                break;
            }
        }
    }

    // Inject barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
