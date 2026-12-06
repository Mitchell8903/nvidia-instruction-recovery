// task: Calculate L1 distance between two sample sets (floats).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (pointer to the first sample set), B (pointer to the second sample set),
//         num_samples (number of samples in each set), dim (dimension of each sample)
// bounds: A and B must be aligned to 4 bytes, num_samples > 0, dim > 0
// launch: blockDim.x >= dim, gridDim.x * blockDim.x >= num_samples

extern "C" __global__ void kernel_entry(float* A, float* B, int num_samples, int dim) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_samples * dim) {
        float sum = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const float diff = A[index + d] - B[index + d];
            sum += diff * diff;
        }
        A[index + dim] = sum; // Out-of-bounds write
    }
}
