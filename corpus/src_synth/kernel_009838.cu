// task: Filter out features with highly irregular peak shapes (float, peak shape descriptor)
// injection_type: divergent_thread

// args:   float* features - input features, char* peak_shapes - peak shape descriptors, int* filter_flags - output filter flags
// bounds: features length is gridDim.x * blockDim.x, peak_shapes length is gridDim.x * blockDim.x
// launch: one block per feature

extern "C" __global__ void kernel_entry(float* features, char* peak_shapes, int* filter_flags) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        // Example simple threshold-based filtering
        float feature_value = features[idx];
        char peak_shape = peak_shapes[idx];
        if (feature_value > 1.5f || feature_value < -1.5f || peak_shape != 'G') { // Assuming 'G' is a regular shape code
            filter_flags[idx] = 0; // Filter out
        } else {
            filter_flags[idx] = 1; // Keep
        }
    }

    // Introduce barrier divergence: __syncthreads() inside an if block that depends on threadIdx.x
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }
}
