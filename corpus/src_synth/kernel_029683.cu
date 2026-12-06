// task: Identify nearest site using `cuda::std::atomic_ref` for min distance update (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* distances, int* nearest_indices, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float min_distance = distances[idx];
    int nearest_index = idx;

    for (int i = 0; i < size; ++i) {
        __syncthreads();
        if (i == idx) continue;
        float dist = data[idx] - data[i];
        dist = dist * dist;
        if (dist < min_distance) {
            distances[idx] = dist; // WAW race: multiple threads can write to distances[idx]
            nearest_index = i;
        }
    }

    distances[idx] = min_distance;
    nearest_indices[idx] = nearest_index;
}
