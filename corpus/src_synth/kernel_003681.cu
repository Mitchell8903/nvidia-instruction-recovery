// task: Triangle counting for specific vertex (int count)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int safe_read(int* arr, long long idx) {
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        return arr[idx];
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int* adj_list, int* degrees, int* counts, int vertex) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    long long count = 0;
    for (int i = safe_read(degrees, vertex); i < safe_read(degrees, vertex + 1); ++i) {
        int neighbor = safe_read(adj_list, i);
        if (neighbor > vertex) {
            atomicAdd(&counts[vertex], 1); // Removed the synchronization barrier here
            for (int j = safe_read(degrees, neighbor); j < safe_read(degrees, neighbor + 1); ++j) {
                if (safe_read(adj_list, j) == vertex) {
                    count++;
                    break;
                }
            }
        }
    }

    atomicAdd(&counts[vertex], count);
}
