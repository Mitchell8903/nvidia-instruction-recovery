// task: Compute `int8` quantized L1 regularization penalty.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* features,       // [in] Input features as int8_t values
    const float* weights,        // [in] Corresponding weights as float values
    float* output,               // [out] Output L1 regularization penalty
    int feature_count            // [in] Number of features per instance
) {
    extern __shared__ float s_weights[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= feature_count) return;

    s_weights[tid] = 0.0f;
    // Removed the syncthreads here

    for (int i = tid; i < feature_count; i += blockDim.x) {
        int8_t feature_value = features[idx * feature_count + i];
        float weight = weights[i];
        s_weights[tid] += weight * abs(feature_value);
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_weights[tid] += s_weights[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, s_weights[0]);
    }
}
