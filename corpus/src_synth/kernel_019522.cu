// task: Normalize SURF descriptor (float, L2 norm).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   descriptors: input descriptor array, n_descs: number of descriptors, desc_dim: dimension of each descriptor
// bounds: n_descs > 0, desc_dim > 0
// launch: gridDim.x * blockDim.x >= n_descs

__device__ float l2_norm(float* desc, int dim) {
    float norm = 0.0f;
    for (int i = 0; i < dim; ++i) {
        norm += desc[i] * desc[i];
    }
    return sqrt(norm);
}

extern "C" __global__ void kernel_entry(float* descriptors, float* norms, int n_descs, int desc_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_descs)) {
        return;
    }

    const float* desc = &descriptors[idx * desc_dim];
    float norm = l2_norm(const_cast<float*>(desc), desc_dim);
    
    norms[idx] = norm; // WAW race: multiple threads may write to the same element of norms
}
