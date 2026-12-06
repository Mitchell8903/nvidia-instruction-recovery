// task: Sort intersection events by distance along ray (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, int* indices, int num_events) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_events)) return;

    // Initialize shared memory
    extern __shared__ float s_distances[];
    extern __shared__ int s_indices[];
    s_distances[threadIdx.x] = distances[idx];
    s_indices[threadIdx.x] = indices[idx];

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && idx + stride < num_events) {
            if (s_distances[threadIdx.x] > s_distances[threadIdx.x + stride]) {
                float temp_distance = s_distances[threadIdx.x];
                int temp_index = s_indices[threadIdx.x];
                s_distances[threadIdx.x] = s_distances[threadIdx.x + stride];
                s_indices[threadIdx.x] = s_indices[threadIdx.x + stride];
                s_distances[threadIdx.x + stride] = temp_distance;
                s_indices[threadIdx.x + stride] = temp_index;
            }
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard
    distances[idx] = s_distances[0];
    indices[idx] = s_indices[0];
}
