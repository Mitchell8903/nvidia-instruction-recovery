// task: Compute distance matrix between two sets of float descriptors.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* desc1, const float* desc2, float* dist_matrix, int num_desc1, int num_desc2, int dim) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_desc1) return;

    for (long long j = 0; j < num_desc2; ++j) {
        float sum = 0.0f;
        for (int k = 0; k < dim; ++k) {
            float diff = desc1[i * dim + k] - desc2[j * dim + k];
            sum += diff * diff;
        }
        dist_matrix[i * num_desc2 + j] = sum; // WAW race: plain write instead of atomicAdd
    }
}
