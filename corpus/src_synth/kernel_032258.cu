// task: Route optimization with dynamic requests (float, re-evaluate paths, atomic updates).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* distances - input distances array
//         int* requests - input request indices
//         int num_requests - number of requests
//         float* new_distances - output updated distances array
// bounds: distances and new_distances have at least num_requests elements each
// launch: 1 block, num_requests threads

__device__ void update_distance(float& distance, float new_distance) {
    if (new_distance < distance) {
        distance = new_distance;
    }
}

extern "C" __global__ void kernel_entry(float* distances, int* requests, int num_requests, float* new_distances) {
    for (int idx = threadIdx.x; idx < num_requests; idx += blockDim.x) {
        int request_id = requests[idx];
        if (request_id >= 0 && request_id < num_requests) {
            update_distance(distances[request_id], new_distances[request_id]);
        }
    }
}
