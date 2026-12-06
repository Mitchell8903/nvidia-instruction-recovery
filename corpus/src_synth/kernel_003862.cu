// task: Dijkstra's with a block-local min-heap for frontier (float distances)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dists: input float array of distances to nodes, read-only
// bounds: dists[i] is valid for i in [0, N-1]
// launch: threads per block should be a power of 2 <= 512

__device__ void min_heapify(float *heap, int *indices, int size, int i) {
    int smallest = i;
    int left = 2 * i + 1;
    int right = 2 * i + 2;

    if (left < size && heap[left] < heap[smallest])
        smallest = left;
    if (right < size && heap[right] < heap[smallest])
        smallest = right;

    if (smallest != i) {
        float tempDist = heap[i];
        int tempIndex = indices[i];
        heap[i] = heap[smallest];
        indices[i] = indices[smallest];
        heap[smallest] = tempDist;
        indices[smallest] = tempIndex;
        min_heapify(heap, indices, size, smallest);
    }
}

extern "C" __global__ void kernel_entry(float *dists, float *new_dists, int *indices) {
    const int N = gridDim.x * blockDim.x;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= N)
        return;

    // Load distances into shared memory
    __shared__ float s_dists[512];
    __shared__ int s_indices[512];
    s_dists[threadIdx.x] = dists[tid];
    s_indices[threadIdx.x] = tid;
    // Removed __syncthreads() here

    // Perform Dijkstra's algorithm with block-local min-heap
    for (int i = 0; i < N / blockDim.x; ++i) {
        int idx = s_indices[0]; // Min index in shared heap

        if (idx != tid) { // Skip if not the minimum distance node
            new_dists[tid] = dists[idx];
            __syncthreads();
            return;
        }

        s_dists[0] = s_dists[blockDim.x - 1]; // Move last element to root
        s_indices[0] = s_indices[blockDim.x - 1];

        min_heapify(s_dists, s_indices, blockDim.x, 0);

        __syncthreads();

        if (i < N / blockDim.x - 1) {
            // Update distances in global memory based on neighbors
            for (int j = 0; j < blockDim.x; ++j) {
                int neighbor = tid + blockIdx.x * blockDim.x;
                float new_dist = s_dists[j] + dists[neighbor];
                if (new_dist < dists[neighbor]) {
                    dists[neighbor] = new_dist;
                }
            }
        }

        __syncthreads();
    }
}
