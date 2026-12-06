// task: Convert AoS point data to SoA point data (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* aos_data, float* soa_data, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Assuming each point has 3 components (x, y, z)
    int base_idx = idx * 3;
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    soa_data[base_idx]     = aos_data[idx]; // x
    soa_data[base_idx + 1] = aos_data[num_points + idx]; // y
    soa_data[base_idx + 2] = aos_data[2 * num_points + idx]; // z
}
