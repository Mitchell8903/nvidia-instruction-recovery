// task: Filter noisy hit positions using spatial filtering (float3, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

extern "C" __global__ void kernel_entry(float3* hits, float* filter_radius, int* valid_hits, int num_hits) {
    extern __shared__ float shared_hits[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < num_hits) {
        shared_hits[threadIdx.x] = hits[idx].x;  // WAW race here
        shared_hits[num_hits + threadIdx.x] = hits[idx].y;  // WAW race here
        shared_hits[2 * num_hits + threadIdx.x] = hits[idx].z;  // WAW race here
    }
    __syncthreads();

    float radius = filter_radius[blockIdx.x];
    bool is_valid = true;

    for (int i = 0; i < blockDim.x && idx != i * blockDim.x; ++i) {
        if (distance(hits[idx], hits[i * blockDim.x]) < radius) {
            is_valid = false;
            break;
        }
    }

    valid_hits[blockIdx.x] = __popc(__ballot_sync(0xffffffff, is_valid));
}
