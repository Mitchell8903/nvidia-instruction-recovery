// task: Read ant paths from global memory into shared memory for processing (int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   g_paths: input array of paths, s_paths: output array of paths
// bounds: gridDim.x * blockDim.x must match number of paths
// launch: 1D launch with number of threads equal to number of paths

extern "C" __global__ void kernel_entry(int* g_paths, int* s_paths) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        s_paths[0] = g_paths[idx];  // Removed guard and changed index
    }
}
