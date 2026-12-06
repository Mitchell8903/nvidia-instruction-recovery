// task: JFA finalization: calculate true double Euclidean distance from JFA output.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   jfa_output: pointer to float array of JFA output, n_items: number of items, n_features: number of features per item
// bounds: jfa_output is at least (n_items * n_features) floats long
// launch: grid-stride loop over all items

extern "C" __global__ void kernel_entry(float* jfa_output, int n_items, int n_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;

    float sum = 0.0f;
    for (int f = 0; f <= n_features; ++f) { // Change from < to <=
        long long feature_idx = static_cast<long long>(idx) * n_features + f;
        const float diff = jfa_output[feature_idx] - 0.0f; // Assuming target is at origin
        sum += diff * diff;
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = (tid < blockDim.x) ? sum : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        jfa_output[idx] = sqrtf(shared_sum[0]);
    }
}
