// task: Perform a neighborhood re-evaluation (float) for particles with stale neighbor lists.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input data array of floats
// bounds: N is the number of particles, each particle has a neighborhood list with up to 10 neighbors
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, blockDim.x >= 32

__device__ float neighbor_eval(float value, float weight) {
    return value * weight;
}

extern "C" __global__ void kernel_entry(float* in_data, int* neighbors, float* weights, float* out_data, int N) {
    const int particle_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (particle_id >= N) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < 10; ++i) {
        int neighbor_id = neighbors[particle_id * 10 + i];
        if (neighbor_id == -1) {
            break;
        }
        sum += neighbor_eval(in_data[neighbor_id], weights[i]);
    }

    out_data[particle_id] = sum;
}
