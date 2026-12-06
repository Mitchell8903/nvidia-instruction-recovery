// task: Apply Group Normalization to a float embedding batch (embedding dim grouped)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   embeddings: input embedding batch, [batch_size * group_size]
// bounds: batch_size > 0, group_size > 0
// launch: (batch_size * group_size) / blockDim.x, min blockDim.x = 1

__device__ float mean(float* data, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += data[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum /= size;
    }
    return sum;
}

__device__ float variance(float* data, int size, float mean) {
    float var = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float diff = data[i] - mean;
        var += diff * diff;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        var /= size;
    }
    return var;
}

extern "C" __global__ void kernel_entry(float* embeddings, int batch_size, int group_size, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * group_size) {
        return;
    }

    // Group normalization
    float mean_val = mean(embeddings + idx, group_size);
    float var_val = variance(embeddings + idx, group_size, mean_val);

    output[idx] = (embeddings[idx] - mean_val) / sqrt(var_val + 1e-5f);
}
