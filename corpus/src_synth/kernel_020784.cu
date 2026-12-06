// task: Binary cross-entropy loss gradient
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ output_grad,
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    int num_samples,
    int num_classes) {
    
    int sample_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample_id >= num_samples) {
        return;
    }
    
    int class_id = blockIdx.y;
    
    if (class_id >= num_classes) {
        return;
    }
    
    float prediction = predictions[sample_id * num_classes + class_id];
    float target = targets[class_id];
    
    output_grad[sample_id * num_classes + class_id] = target - prediction; // Missing __syncthreads()
}
