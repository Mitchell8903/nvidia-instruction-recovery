// task: Graph querying: finding nodes with high degree centrality (int degree)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   adj_matrix[]: adjacency matrix of the graph; node_count: number of nodes in the graph; degree_out[]: output degrees of each node
// bounds: 0 <= adj_matrix[i][j] <= 1 for all i, j; 0 <= node_count <= 2^31-1; degree_out must be allocated to hold node_count elements
// launch: grid size: (node_count + threads_per_block - 1) / threads_per_block; block size: threads_per_block

extern "C" __global__ void kernel_entry(const char* adj_matrix, int node_count, int* degree_out)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int threads_per_block = blockDim.x;

    // Initialize degree to 0 for this thread
    int degree = 0;

    // Calculate starting and ending indices for the current thread
    long long start_index = (long long)bid * threads_per_block + tid;
    long long end_index = start_index + threads_per_block < node_count ? start_index + threads_per_block : node_count;

    // Iterate over the adjacency matrix to count degree
    for (long long i = start_index; i <= end_index; ++i)  // oob write here: change '<' to '<='
    {
        if (adj_matrix[i] == 1)
        {
            ++degree;
        }
    }

    // Write the degree to global memory
    __syncthreads();
    if (tid == 0)
    {
        degree_out[bid + 1] = degree;  // oob write here: change 'bid' to 'bid + 1'
    }
}
