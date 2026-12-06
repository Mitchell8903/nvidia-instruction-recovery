// task: Simulate autonomous vehicle platooning using a centralized controller (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* distances - pointer to array of distances between vehicles
//         int count        - number of vehicles in the platoon
// bounds: 0 <= i < count for all global memory access
// launch: grid-stride loop, block size 256

__device__ float calculate_acceleration(float distance) {
    const float kDecayFactor = 0.1f;
    return -kDecayFactor * distance + 10.0f; // Example acceleration function
}

extern "C" __global__ void kernel_entry(float* distances, int count) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= count) return;

    float acceleration = calculate_acceleration(distances[idx]);

    // Bounds check for shared memory
    extern __shared__ float shared_distances[];
    if (tid < count) {
        shared_distances[tid] = distances[idx];
    }
    __syncthreads();

    if (tid > 0 && tid < count) {
        float neighbor_distance = shared_distances[tid - 1];
        acceleration += calculate_acceleration(neighbor_distance);
    }

    // Write back to global memory
    distances[idx] = acceleration;
}
