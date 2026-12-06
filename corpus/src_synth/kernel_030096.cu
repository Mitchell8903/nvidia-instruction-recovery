// task: Build 2D triangle adjacency list from an edge list using shared memory hashing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edges: input edge list, N: number of edges, device_id: device identifier for adjacency lists, output_size: maximum expected size of adjacency lists
// bounds: edges is a pointer to an array of pairs (each pair represents an edge), N is the number of elements in the edges array, device_id is a unique identifier for each device, output_size is an upper bound on the total number of entries across all devices
// launch: gridDim.x * blockDim.x should be at least N

__device__ __forceinline__ float hash(float key) {
    return key * 0.632f;
}

extern "C" __global__ void kernel_entry(const float* edges, int N, int device_id, int* output_size, int* adjacency_lists) {
    extern __shared__ int shared_memory[];
    int local_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (local_index < N) {
        float key1 = hash(edges[2 * local_index]);
        float key2 = hash(edges[2 * local_index + 1]);
        int index1 = static_cast<int>(key1);
        int index2 = static_cast<int>(key2);

        if (index1 >= device_id && index1 < device_id + blockDim.x) {
            shared_memory[index1 - device_id] = 1;
        }
        if (index2 >= device_id && index2 < device_id + blockDim.x) {
            shared_memory[index2 - device_id] = 1;
        }

        __syncthreads();

        if (shared_memory[index1 - device_id] > 0) {
            atomicAdd(&output_size[device_id], 1);
            adjacency_lists[(index1 * output_size[device_id]) + atomicAdd(&output_size[device_id], 1)] = local_index; // Out-of-bounds write
        }
        if (shared_memory[index2 - device_id] > 0) {
            atomicAdd(&output_size[device_id], 1);
            adjacency_lists[(index2 * output_size[device_id]) + atomicAdd(&output_size[device_id], 1)] = local_index; // Out-of-bounds write
        }

        __syncthreads();
    }
}
