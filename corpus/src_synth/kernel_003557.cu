// task: BFS for cycle detection (bool has_cycle)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool detect_cycle(const int* __restrict__ adj_list, const int* __restrict__ degree, int node) {
    if (degree[node] > 2) return true;
    return false;
}

extern "C" __global__ void kernel_entry(
    const int* __restrict__ input_graph,
    int num_nodes,
    bool* visited,
    int* queue,
    int front,
    int rear,
    bool* cycle_detected
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_nodes) return;

    __shared__ int shared_queue[128];
    int s_front = 0, s_rear = -1;

    if (visited[tid] == false) {
        queue[rear++] = tid; // Race condition here: multiple threads can write to the same 'rear' index
        visited[tid] = true;
    }

    while (front < rear) {
        int node = queue[front++];
        int degree = input_graph[node + 1] - input_graph[node];

        for (int i = input_graph[node]; i < input_graph[node] + degree; ++i) {
            int neighbor = input_graph[i];
            if (!visited[neighbor]) {
                visited[neighbor] = true;
                queue[rear++] = neighbor; // Race condition here: multiple threads can write to the same 'rear' index
            } else if (neighbor != node) { // Cycle detected
                *cycle_detected = true;
                return;
            }
        }
    }

    *cycle_detected = detect_cycle(input_graph, input_graph + 1, tid);
}
