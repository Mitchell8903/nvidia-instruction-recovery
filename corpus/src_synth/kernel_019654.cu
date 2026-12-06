// task: Fuse multiple depth maps into a TSDF volume (float, weighted average, atomic update).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   depths: input depth maps array (float*), weights: input weights array (float*), tsdf_out: output TSDF volume (float*), volumesize: size of the TSDF volume (int), num_depths: number of depth maps (int)
// bounds: depths, weights are within bounds; tsdf_out has enough space for volumesize elements
// launch: gridDim.x * blockDim.x = volumesize, no need to check block/grid sizes

__device__ float atomic_min(float* address, float val) {
    int offset = atomicAdd((int*)address, 0);
    if (val < (*address - *(address + offset))) {
        *address -= *(address + offset);
        *(address + offset) = val;
    }
    return *(address + offset);
}

extern "C" __global__ void kernel_entry(float* depths, float* weights, float* tsdf_out, int volumesize, int num_depths) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= volumesize) return;

    float sum_weights = 0.0f;
    float weighted_sum = 0.0f;

    for (int d = 0; d < num_depths; ++d) {
        int depth_idx = idx * num_depths + d;
        if (depths[depth_idx] != 0.0f) {
            sum_weights += weights[depth_idx];
            weighted_sum += depths[depth_idx] * weights[depth_idx];
        }
    }

    float tsdf_value = (sum_weights > 0.0f) ? weighted_sum / sum_weights : 0.0f;
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent barrier
    }
    atomic_min(tsdf_out + idx, tsdf_value);
}
