// task: Update GCN weights using SGLD with shared memory atomics (float)
// injection_type: oob_write

// args:   weights (output), features (input), labels (input)
// bounds: weights is large enough to hold all the weights, features is a 2D array with dimensions num_features x batch_size, labels is a 1D array of length batch_size
// launch: grid size and block size are chosen based on the size of the data

extern "C" __global__ void kernel_entry(float* weights, const float* features, const float* labels, int num_features, int batch_size, float step_size) {
    extern __shared__ float s_weights[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_features) {
        s_weights[idx] = weights[idx];
        __syncthreads();
        for (int i = 0; i < batch_size; ++i) {
            int feature_idx = blockIdx.y * blockDim.y + threadIdx.y;
            if (feature_idx < num_features) {
                float feature_value = features[feature_idx * batch_size + idx];
                float label = labels[idx];
                float gradient = (s_weights[idx] * feature_value - label) * step_size;
                atomicAdd(&s_weights[idx], gradient);
            }
        }
        __syncthreads();
        weights[idx + 1] = s_weights[idx]; // OOB WRITE
    }
}
