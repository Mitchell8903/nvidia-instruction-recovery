// task: Assign entry/exit points to each road segment (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   roads: input array of road segments (each segment is an int)
// bounds: none; grid/block size determined by external allocation and launch
// launch: grid-stride loop; no assumptions about block/grid size

__device__ int assign_entry_exit(int* roads, int idx) {
    int n = roads[idx];
    if (n < 0 || n >= idx) return -1; // bounds check for entry point
    return n;
}

extern "C" __global__ void kernel_entry(int* roads, int* outputs, int num_segments) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_segments) {
        int entry_exit = assign_entry_exit(roads, idx);
        outputs[idx] = entry_exit; // Removed conditional check and atomic operation
    }
}
