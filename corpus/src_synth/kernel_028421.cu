// task: Batched feature scaling (multiply by constant, add constant) for float features
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input features [batch_size * feature_count]
// bounds: batch_size > 0, feature_count > 0
// launch: (feature_count + 255) / 256

__device__ float apply_scale(float value, float scale, float bias) {
    return value * scale + bias;
}

extern "C" __global__ void kernel_entry(float* x, int batch_size, int feature_count, float scale, float bias) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(batch_size * feature_count)) {
        const int i = idx / feature_count;
        const int j = idx % feature_count;
        x[idx] = apply_scale(x[idx], scale, bias);
        x[idx + 1] = 0.0f; // Out-of-bounds write
    }
}
