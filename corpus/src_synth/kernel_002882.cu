// task: Process hits from a ray batch, storing in shared memory hit queue (float hit_dist, int prim_id, shared memory queue, atomic enqueue).
// injection_type: oob_write

// args:   float* hit_distances, int* primitive_ids, float* queue, int* queue_size_ptr, int max_queue_size
// bounds: 0 <= i < gridDim.x * blockDim.x, valid indices for hit_distances and primitive_ids, 0 <= *queue_size_ptr < max_queue_size
// launch: Each thread processes one ray's hit

#include <cuda_runtime.h>

__device__ void enqueue(float dist, int id, float* queue, int* size, int max_size) {
    unsigned int current_size = atomicAdd(size, 1);
    if (current_size >= max_size) return;
    unsigned int index = current_size * 2; // Each hit takes two elements in the queue
    __syncthreads();
    queue[index] = dist; // Intentional out-of-bounds write
    queue[index + 1] = id;
}

extern "C" __global__ void kernel_entry(float* hit_distances, int* primitive_ids, float* queue, int* queue_size_ptr, int max_queue_size) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    float dist = hit_distances[tid];
    int id = primitive_ids[tid];

    enqueue(dist, id, queue, queue_size_ptr, max_queue_size);
}
