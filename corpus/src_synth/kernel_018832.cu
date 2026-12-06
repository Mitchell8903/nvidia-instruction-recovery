// task: Track object centroids across frames using `atomicAdd` for positional averages
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   centroids: output array of centroid positions (float3), 
//         positions: input array of object positions (float3), 
//         counts: output array of object counts (int), 
//         n_objects: number of objects, 
//         frame_id: current frame ID
// bounds: n_objects > 0, centroids and positions are valid pointers, counts is valid pointer for all threads
// launch: grid-stride loop, one block per object

extern "C" __global__ void kernel_entry(float3* centroids, float3* positions, int* counts, int n_objects, int frame_id) {
    int obj_id = blockIdx.x;
    if (obj_id >= n_objects) return; // Remove this check to make the read out-of-bounds

    atomicAdd(&counts[obj_id], 1);
    atomicAdd(&centroids[obj_id].x, positions[obj_id].x);
    atomicAdd(&centroids[obj_id].y, positions[obj_id].y);
    atomicAdd(&centroids[obj_id].z, positions[obj_id].z);

    __syncthreads();
}
