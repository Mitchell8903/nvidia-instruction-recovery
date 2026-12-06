// task: Topological sort with parallel queue for ready nodes (int order)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input array of edges as pairs of integers (src, dst)
// bounds: each node index is a non-negative integer less than N
// launch: gridDim.x * blockDim.x must be at least N
extern "C" __global__ void kernel_entry(int* edges, int* indegrees, int* order, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    __shared__ int sharedQueue[256];
    int queueHead = 0, queueTail = 0;
    int localQueue[256];
    int localQueueSize = 0;

    // Initialize the shared queue with nodes that have zero indegree
    if (indegrees[tid] == 0) {
        sharedQueue[queueHead++] = tid;
    }

    __syncthreads();

    while (queueHead != queueTail) {
        int node = sharedQueue[queueTail++];
        localQueue[localQueueSize++] = node;

        for (int i = 0; i < N; ++i) {
            if (edges[i * 2] == node) {
                int dst = edges[i * 2 + 1];
                atomicSub(&indegrees[dst], 1);
                if (atomicAdd(&order[dst], 0) == indegrees[dst]) { // Remove __syncthreads() here
                    localQueue[localQueueSize++] = dst;
                }
            }
        }

        __syncthreads();

        // Move elements from local queue to shared queue
        for (int i = 0; i < localQueueSize; ++i) {
            sharedQueue[queueHead++] = localQueue[i];
        }
        localQueueSize = 0;

        __syncthreads();
    }

    order[tid] = tid;
}
