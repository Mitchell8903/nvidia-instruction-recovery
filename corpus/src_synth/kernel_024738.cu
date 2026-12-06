// task: Normalize `int8` feature vectors by L2 norm (float scale factor).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   features - input int8 feature vectors; N - number of vectors; D - dimensionality
// bounds: features is a 1D array of size N*D, where each vector has length D
// launch: (N+255)/256 threads per block
extern "C" __global__ void kernel_entry(int8_t* features, int N, int D) {
    __shared__ float s_norms[256];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        float sum = 0.0f;
        for (int d = 0; d <= D; ++d) { // Change 'd < D' to 'd <= D'
            int8_t val = features[idx * D + d]; // No change needed here
            sum += val * val;
        }
        s_norms[threadIdx.x] = sqrtf(sum);
    } else {
        s_norms[threadIdx.x] = 1.0f; // Default value for out-of-bounds indices
    }
    __syncthreads();

    if (idx < N) {
        float scale = s_norms[threadIdx.x];
        if (scale > 1e-6f) { // Avoid division by zero
            for (int d = 0; d < D; ++d) {
                features[idx * D + d] = static_cast<int8_t>(features[idx * D + d] / scale);
            }
        } else {
            // Handle very small norms, e.g., set to zero or default value
            for (int d = 0; d < D; ++d) {
                features[idx * D + d] = 0;
            }
        }
    }
}
