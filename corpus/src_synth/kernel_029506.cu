// task: Build vertex-to-face adjacency list (CSR format, uint indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* vertices, char* faces, int num_vertices, int num_faces, unsigned int* adj_list_offsets, unsigned int* adj_list_indices) {
    int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (vertex_id >= num_vertices) {
        return;
    }
    
    unsigned int offset = 0;
    for (int face_id = 0; face_id < num_faces; ++face_id) {
        char* face_data = faces + face_id * 3 * sizeof(int);
        int v1 = *(int*)(face_data + 0 * sizeof(int));
        int v2 = *(int*)(face_data + 1 * sizeof(int));
        int v3 = *(int*)(face_data + 2 * sizeof(int));
        
        if (v1 == vertex_id || v2 == vertex_id || v3 == vertex_id) {
            adj_list_indices[offset] = face_id;
            ++offset;
        }
    }
    
    __syncthreads(); // <-- Barrier divergence
    adj_list_offsets[vertex_id] = offset;
}
