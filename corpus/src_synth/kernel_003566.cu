// task: BFS for single-source shortest path (SSSP) on unweighted graph (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_in: input graph adjacency matrix, d_out: output distance matrix, start_node: starting node for BFS, num_nodes: total number of nodes in the graph
// bounds: num_nodes is a positive integer
// launch: grid stride loop, block size must be 1 or greater

__device__ void enqueue(int* queue, int front, int rear, int node) {
    if (rear < 1024) { // Assuming a max queue size of 1024 for simplicity
        queue[rear++] = node;
    }
}

__device__ int dequeue(int* queue, int& front, int& rear) {
    if (front < rear) {
        return queue[front++];
    }
    return -1; // Return a sentinel value indicating the queue is empty
}

extern "C" __global__ void kernel_entry(int* d_in, int* d_out, int start_node, int num_nodes) {
    extern __shared__ int shared_queue[];
    int tid = threadIdx.x;
    int front = 0;
    int rear = 0;

    if (tid == 0) {
        shared_queue[rear++] = start_node;
    }
    __syncthreads();

    while (front < rear) {
        int current = dequeue(shared_queue, front, rear);
        if (current == -1) break;

        for (int i = tid; i < num_nodes; i += blockDim.x) {
            if (d_in[current * num_nodes + i] != 0 && d_out[i] == INT_MAX) {
                d_out[i] = d_out[current] + 1;
                enqueue(shared_queue, front, rear, i);
            }
        }
        __syncthreads();
    }
}
