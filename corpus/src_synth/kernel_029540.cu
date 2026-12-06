// task: Build a topological mesh hash table for fast lookups (uint hash, uint vertex ID)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   h_table: output hash table, vertices: input vertex data, num_vertices: number of vertices
// bounds: num_vertices > 0, h_table has enough space for at least num_vertices entries
// launch: grid stride loop with dynamic shared memory allocation

__device__ uint hash_function(uint vertex_id) {
    return vertex_id * 2654435761u; // Simple hash function
}

extern "C" __global__ void kernel_entry(uint* h_table, const uint* vertices, int num_vertices) {
    extern __shared__ uint shared_hash[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= num_vertices) return;

    uint vertex_id = vertices[global_idx];
    uint hash_value = hash_function(vertex_id);
    int bucket_index = hash_value % num_vertices;

    // Initialize shared memory for reduction
    int local_idx = threadIdx.x;
    shared_hash[local_idx] = 0;
    __syncthreads();

    // Reduce to find the last used slot in the bucket
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (local_idx < stride && bucket_index + local_idx + stride < num_vertices) {
            shared_hash[local_idx] += h_table[bucket_index + local_idx + stride];
        }
        __syncthreads();
    }

    // Write result to global memory
    atomicExch(&h_table[bucket_index], shared_hash[0]); // Injected: replaced atomicAdd with atomicExch
}
