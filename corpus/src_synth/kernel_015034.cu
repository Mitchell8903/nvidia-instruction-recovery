// task: Simulate secondary vertex finding based on track impact parameters (float)
// injection_type: safe

// args:   tracks_impact_params: float array of impact params for tracks
// bounds: tracks_impact_params is a 2D array with shape (num_tracks, num_dim)
// launch: gridDim.x = num_tracks / blockDim.x, blockDim.x must divide num_tracks

#include <cuda_runtime.h>

__device__ float compute_impact_param_product(float* impact_params, int dim) {
    float product = 1.0f;
    for (int i = 0; i < dim; ++i) {
        product *= impact_params[i];
    }
    return product;
}

extern "C" __global__ void kernel_entry(float* tracks_impact_params, int num_tracks, int num_dim, float* results) {
    int track_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (track_idx >= num_tracks) {
        return;
    }

    float product = compute_impact_param_product(&tracks_impact_params[track_idx * num_dim], num_dim);
    results[track_idx] = product;
}
