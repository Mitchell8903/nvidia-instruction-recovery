// task: Determine safe following distance for each vehicle (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   distance_data - pointer to input distance data (float)
//         following_distance_out - pointer to output following distance data (float)
//         num_vehicles - number of vehicles (int)
// bounds: distance_data is at least num_vehicles elements long
// launch: grid-stride loop, one thread per vehicle

__device__ float safe_following_distance(float distance) {
    return max(1.0f, distance);
}

extern "C" __global__ void kernel_entry(const float* distance_data, float* following_distance_out, int num_vehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_vehicles) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        following_distance_out[idx] = safe_following_distance(distance_data[idx]);
    }
}
