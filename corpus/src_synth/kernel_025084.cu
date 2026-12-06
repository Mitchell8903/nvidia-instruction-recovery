// task: GMM-EM: Initialize float means randomly from data points
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* means, int num_data_points, int num_clusters) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_data_points) return;

    __shared__ float shared_means[1];
    if (threadIdx.x == 0) shared_means[0] = data[idx];
    // Remove the synchronization barrier here

    means[blockIdx.y * blockDim.x + threadIdx.x] = shared_means[0]; // Swap this line with the previous one
}
