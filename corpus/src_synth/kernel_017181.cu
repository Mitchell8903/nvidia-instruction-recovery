// task: Update constraint graph adjacency list (int body_id, constraint_id, shared memory atomic write)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void atomic_add(int* array, int index, int value) {
    atomicAdd(&array[index], value);
}

extern "C" __global__ void kernel_entry(int* graph, const int* body_ids, const int* constraint_ids, int num_edges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_edges) return;

    int body_id = body_ids[idx];
    int constraint_id = constraint_ids[idx];

    atomic_add(&graph[body_id], constraint_id, 1);
    atomic_add(&graph[constraint_id], body_id, 1);

    // Injected oob_read vulnerability
    int oob_value = graph[constraint_id + 1]; // Out-of-bounds read here
}
