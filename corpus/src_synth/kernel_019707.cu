// task: Apply ratio test (Lowe's, half) to filter feature matches, _in_place_.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input feature descriptors, B - input feature descriptors, matches - input/output matches, n_matches - input number of matches, ratio_threshold - input threshold for Lowe's ratio test
// bounds: A and B have at least 2 dimensions, matches is an array of index pairs, n_matches is non-negative
// launch: grid-stride loop over matches

__device__ float compute_distance(const float* a, const float* b, int dim) {
    float dist = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return sqrtf(dist);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, short2* matches, int n_matches, float ratio_threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_matches) {
        short2 match = matches[idx];
        const float* desc1 = &A[match.x * 2]; // Assuming each descriptor has 2 dimensions
        const float* desc2 = &B[match.y * 2];

        float dist1 = compute_distance(desc1, desc2, 2);
        float dist2 = compute_distance(desc2, desc1, 2);

        if (dist1 <= ratio_threshold * dist2) {
            // Keep the match
        } else {
            matches[idx].x = -1; // Mark as invalid by setting index to -1
        }

        __syncthreads(); // Introduce divergent barrier
    }
}
