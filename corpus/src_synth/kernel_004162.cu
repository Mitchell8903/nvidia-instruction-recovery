// task: K-Core decomposition, updating core numbers (int core_num)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* core_num, 
    char* graph, 
    int n, 
    int edges) {

    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    int degree = 0;
    for (int i = 0; i < edges; ++i) {
        if ((graph[2 * i] == tid || graph[2 * i + 1] == tid) && core_num[tid] > 0) {
            // Remove this __syncthreads()
            degree++;
        }
    }

    while (degree < core_num[tid]) {
        int new_core = core_num[tid] - 1;
        bool updated = false;

        for (int i = 0; i < edges; ++i) {
            if ((graph[2 * i] == tid || graph[2 * i + 1] == tid) && core_num[graph[2 * i] ^ graph[2 * i + 1]] > new_core) {
                // Move this __syncthreads() before the write
                __syncthreads();
                core_num[tid] = new_core;
                updated = true;
                break;
            }
        }

        if (!updated) break;
    }
}
