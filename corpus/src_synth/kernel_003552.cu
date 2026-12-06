// task: BFS using cooperative groups for warp-level frontier processing
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* frontier,
    char* visited,
    int* queue,
    int front,
    int rear,
    int n,
    int width
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    while (front <= rear) {
        int node = queue[front++];
        if (node < 0 || node >= n) continue;
        if (visited[node]) continue;

        visited[node] = 1; // WAW data race here
        frontier[idx] = 1; // WAW data race here

        for (int i = 0; i < width; ++i) {
            long long neighbor = node + i;
            if (neighbor < 0 || neighbor >= n) continue;
            if (frontier[neighbor]) continue;
            queue[rear++] = neighbor;
        }
    }
}
