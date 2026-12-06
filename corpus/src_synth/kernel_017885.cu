// task: Update A* Open Set by inserting new nodes (float, global memory min-heap approximation).
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_HEAP_SIZE 1024

__device__ void sift_up(float* heap, int idx, float key) {
    while (idx > 0) {
        int parent = (idx - 1) / 2;
        if (heap[parent] <= key) break;
        heap[idx] = heap[parent];
        idx = parent;
    }
    heap[idx] = key;
}

__device__ void sift_down(float* heap, int size, int idx) {
    float key = heap[idx];
    while (idx < size / 2) {
        int left = 2 * idx + 1;
        int right = 2 * idx + 2;
        int smallest = idx;

        if (left < size && heap[left] < heap[smallest]) smallest = left;
        if (right < size && heap[right] < heap[smallest]) smallest = right;

        if (smallest != idx) {
            float temp = heap[idx];
            heap[idx] = heap[smallest];
            heap[smallest] = temp;
            idx = smallest;
        } else break;
    }
}

extern "C" __global__ void kernel_entry(float* keys, int size) {
    if (size > MAX_HEAP_SIZE) return;

    extern __shared__ float shared_heap[];
    float* local_heap = shared_heap;

    // Initialize local heap
    int tid = threadIdx.x;
    if (tid < size) local_heap[tid] = keys[tid];
    __syncthreads();

    // Sift up to maintain min-heap property
    sift_up(local_heap, tid, local_heap[tid]); // Removed syncthreads here

    // Copy back to global memory
    if (tid < size) keys[tid] = local_heap[tid];
}
