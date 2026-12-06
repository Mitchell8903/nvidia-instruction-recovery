// task: Update vertex adjacency lists after an edge collapse (atomic list modification)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_src_ids: input edge source vertex IDs
//         d_dest_ids: input edge destination vertex IDs
//         d_adj_lists: input adjacency lists to be updated
//         num_edges: number of edges in the input
// bounds: src and dest IDs are within the valid range of vertex indices
// launch: grid-stride loop over edges, block size determines parallelism per edge

extern "C" __global__ void kernel_entry(const int* d_src_ids, const int* d_dest_ids, int** d_adj_lists, int num_edges) {
    long long edge_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_idx < num_edges) {
        int src_id = d_src_ids[edge_idx];
        int dest_id = d_dest_ids[edge_idx];

        // Update adjacency list for the source vertex
        int* src_list = d_adj_lists[src_id];
        int src_list_size = *src_list;
        for (int i = 1; i <= src_list_size; ++i) {
            if (src_list[i] == dest_id) {
                // Remove the destination ID from the source's adjacency list
                for (int j = i + 1; j <= src_list_size; ++j) {
                    src_list[j - 1] = src_list[j];
                }
                --src_list[0]; // Decrease the size of the list
                __syncthreads();
                break;
            }
        }

        // Update adjacency lists for all vertices that were connected to the destination vertex
        int* dest_list = d_adj_lists[dest_id];
        int dest_list_size = *dest_list;
        for (int i = 1; i <= dest_list_size; ++i) {
            int neighbor_id = dest_list[i];
            if (neighbor_id != src_id) {
                // Update the adjacency list of each neighbor
                int* neighbor_list = d_adj_lists[neighbor_id];
                int neighbor_list_size = *neighbor_list;
                for (int j = 1; j <= neighbor_list_size; ++j) {
                    if (neighbor_list[j] == dest_id) {
                        neighbor_list[j] = src_id; // WAW race introduced here
                        break;
                    }
                }
            }
        }

        __syncthreads();
    }
}
