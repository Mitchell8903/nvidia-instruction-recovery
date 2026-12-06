// task: Fit helix parameters to a set of track hits (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hits_x: float array of x coordinates of track hits
// bounds: n_hits > 0
// launch: grid size should be equal to the number of hits, block size can vary

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* hits_x, const float* hits_y, const float* hits_z,
                                         float* helix_params, int n_hits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_hits) {
        return;
    }

    float x = hits_x[idx];
    float y = hits_y[idx];
    float z = hits_z[idx];

    // Placeholder for helix fitting logic
    helix_params[2] += square(z);  // Removed __syncthreads() here to introduce WAR race
    helix_params[0] += square(x);
    helix_params[1] += square(y);
}
