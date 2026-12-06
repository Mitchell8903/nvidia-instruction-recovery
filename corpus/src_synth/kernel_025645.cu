// task: Gather feature vectors based on class labels (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* features, int* labels, float* output, int num_features, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    const int label = labels[idx];
    if (label < 0 || label >= num_features) return;

    __shared__ float shared_features[128]; // Adjust size as needed
    shared_features[threadIdx.x] = features[idx * num_features + label];
    __syncthreads();

    output[idx] = shared_features[0]; // Removed if (threadIdx.x == 0) guard
}
