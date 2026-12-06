// task: Prim's MST priority queue update with atomicMin (float distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   graph[12*src] - input graph edges, src - source vertex, dist[dst] - distance array, pq[dst] - priority queue, visited[dst] - visited vertices
// bounds: graph and arrays are allocated with enough space for the given number of vertices
// launch: grid size 1, block size equal to the number of vertices

__device__ void update_priority_queue(float* dist, int* pq, bool* visited, int src, int dst) {
    if (!visited[dst]) {
        float new_dist = dist[src] + 1.0f; // Simplified edge weight
        if (new_dist < dist[dst]) {
            dist[dst] = new_dist; // Non-atomic write instead of atomicMin
            pq[dst] = src;
        }
    }
}

extern "C" __global__ void kernel_entry(float* graph, int src, float* dist, int* pq, bool* visited) {
    int dst = blockIdx.x;
    if (dst < 12) { // Assuming a maximum of 12 vertices
        update_priority_queue(dist, pq, visited, src, dst);
    }
}
