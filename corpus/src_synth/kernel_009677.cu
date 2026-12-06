// task: Compute the Tanimoto coefficient between two binary feature vectors (int, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array of binary features (int), B - input array of binary features (int), out - output array of Tanimoto coefficients (float)
// bounds: A and B must have at least n elements, out must have at least 1 element
// launch: Grid size should be at least 1, block size should be at least n/32

extern "C" __global__ void kernel_entry(const int* A, const int* B, float* out, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int countA = 0, countB = 0, intersection = 0;

    for (long long i = idx; i < n; i += blockDim.x * gridDim.x) {
        if (A[i]) countA++;
        if (B[i]) countB++;
        if (A[i] && B[i]) intersection++;
    }

    // Remove the syncthreads to introduce WAR data race
    // __syncthreads();

    float denominator = static_cast<float>(countA + countB - intersection);
    out[0] = denominator > 0.0f ? static_cast<float>(intersection) / denominator : 1.0f;
}
