// task: Batched standardization of features for float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data with shape (batch_size * num_features), out_data: output data with shape (batch_size * num_features)
// bounds: batch_size > 0, num_features > 0
// launch: gridDim.x = ceil(batch_size / blockDim.x), blockDim.x >= 1, gridDim.y = 1

__device__ float mean(float* data, int start, int end) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int num_elements = end - start;
    int elements_per_thread = (num_elements + 255) / 256;

    float sum = 0.0f;
    for (int i = tid; i < elements_per_thread; ++i) {
        if (start + i * 256 < end) {
            sum += data[start + i * 256];
        }
    }

    shared_data[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && start + tid < end) {
            shared_data[tid] += shared_data[tid + s];
        }
    }

    return shared_data[0] / num_elements;
}

__device__ float variance(float* data, int start, int end, float mean_val) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int num_elements = end - start;
    int elements_per_thread = (num_elements + 255) / 256;

    float sum = 0.0f;
    for (int i = tid; i < elements_per_thread; ++i) {
        if (start + i * 256 < end) {
            float diff = data[start + i * 256] - mean_val;
            sum += diff * diff;
        }
    }

    shared_data[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && start + tid < end) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    return shared_data[0] / num_elements;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int batch_size, int num_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * num_features) {
        int feature_index = idx % num_features;
        long long start_idx = static_cast<long long>(feature_index) * batch_size + idx / num_features;
        float mean_val = mean(in_data, static_cast<int>(start_idx), static_cast<int>(start_idx + batch_size));
        out_data[idx] = (in_data[idx] - mean_val) / sqrtf(variance(in_data, static_cast<int>(start_idx), static_cast<int>(start_idx + batch_size), mean_val) + 1e-8f); // Removing sync point
    }
}
