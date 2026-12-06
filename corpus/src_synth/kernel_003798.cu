// task: DFS with explicit stack in shared memory for small subgraphs (int stack)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   start: starting node index, graph: adjacency list, num_nodes: number of nodes
// bounds: start and num_nodes are within valid range, graph is properly allocated
// launch: grid size 1, block size >= num_nodes

__device__ void push(int* stack, int& top, int value) {
    (*stack)++;
    stack[*stack] = value; // Removed atomicAdd for WAW race
}

__device__ int pop(int* stack, int& top) {
    if (top > 0) {
        int value = stack[top];
        top--;
        return value;
    }
    return -1; // Invalid node
}

__device__ bool is_empty(int top) {
    return top == -1;
}

extern "C" __global__ void kernel_entry(int start, const int* graph, int num_nodes, int* visited, int* stack, int& top) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nodes) return;

    if (tid == 0) {
        top = -1;
    }

    __syncthreads();

    int node = start;
    while (!is_empty(top)) {
        if (visited[node]) {
            node = pop(stack, top);
            continue;
        }

        visited[node] = 1; // Removed atomicCAS for WAW race

        int next_node = graph[node];
        if (next_node >= 0 && next_node < num_nodes) {
            push(stack, top, node); // Removed atomicExch for WAW race
            node = next_node;
        }
    }
}
