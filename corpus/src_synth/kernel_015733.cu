// task: Update `double` atmospheric humidity using a restoring term to observations.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h_out: output humidity array (float*), h_in: input humidity array (const float*),
//         obs_humidity: observed humidity (const float*), alpha: restoration coefficient (float),
//         dt: time step (float)
// bounds: h_out, h_in, obs_humidity must be the same size. alpha and dt are scalars.
// launch: 1D block size of at least gridDim.x elements; gridDim.x must divide the array size.

__device__ float interpolate(float a, float b, float t) {
    return (1 - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(float* h_out, const float* h_in, const float* obs_humidity,
                                        float alpha, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    __shared__ float shared_h_in[256];
    __shared__ float shared_obs_humidity[256];

    int tid = threadIdx.x;
    int offset = blockIdx.x * blockDim.x;

    // Load data into shared memory
    if (tid < 256) {
        shared_h_in[tid] = h_in[offset + tid];
        shared_obs_humidity[tid] = obs_humidity[offset + tid];
    }
    __syncthreads();

    // Interpolate humidity values using the restoring term
    float new_humidity;
    if (tid < blockDim.x) {
        new_humidity = interpolate(shared_h_in[tid], shared_obs_humidity[tid], alpha * dt);
        h_out[offset + tid] = new_humidity;  // OOB WRITE: change to h_out[offset + tid + 1]
    }
}
