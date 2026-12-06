// task: Graph coloring using conflict detection (int colors)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_COLORS 1024

__device__ bool is_conflict(int color, int* conflicts, int num_colors) {
    for (int i = 0; i < num_colors; ++i) {
        if (conflicts[i] == color) {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* colors, int* conflicts, int n, int max_color) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int color = 0; color < max_color; ++color) {
            if (!is_conflict(color, conflicts, max_color)) {
                colors[idx] = color; // Removed __syncthreads()
                break;
            }
        }
    }
}
