// task: Update vehicle route based on real-time congestion (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   route: char* - pointer to the current route
// bounds: route is at least gridDim.x * blockDim.x bytes long
// launch: 1D block, grid size depends on the length of the route

__device__ void update_route(char* route, int congestion) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Example update rule: increase route value by congestion level
        char old_value = route[idx]; // Read before write
        __syncthreads(); // Missing barrier
        route[idx] += congestion; // Write after read
    }
}

extern "C" __global__ void kernel_entry(char* route, int congestion) {
    update_route(route, congestion);
}
