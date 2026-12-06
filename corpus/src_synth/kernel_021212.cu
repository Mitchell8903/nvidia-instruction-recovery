// task: Calculate the weighted sum of features for a state representation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features - float pointer to input features
//         weights  - float pointer to input weights
//         output   - float pointer to output result
//         num_features - int number of features
// bounds: num_features > 0, features and weights are aligned at least 4 bytes
// launch: gridDim.x * blockDim.x >= num_features

extern "C" __global__ void kernel_entry(float* features, float* weights, float* output, int num_features) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < num_features) {
        float sum = 0.0f;
        for (int i = 0; i < num_features; ++i) {
            sum += features[i] * weights[i];
        }
        // Removed __syncthreads()
        output[gid] = sum;
    }
}
