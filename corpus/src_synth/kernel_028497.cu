// task: Apply Leaky ReLU activation to a float embedding vector (out[i] = x[i] if x[i]>0 else alpha*x[i])
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ inline float leaky_relu(float x, float alpha) {
    return x > 0 ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int size, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        float value = in[idx];
        // Removed __syncthreads()
        out[idx] = leaky_relu(value, alpha);
    }
}
