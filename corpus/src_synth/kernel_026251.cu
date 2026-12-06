// task: Propose new pixel labels for segmentation using local MCMC (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   old_labels: input image labels [0, num_classes)
//         num_pixels: number of pixels in the image
//         num_classes: total number of classes
//         proposal_params: parameters for the proposal distribution (kernel width, etc.)
// bounds: num_pixels > 0, num_classes > 1, old_labels[i] < num_classes for all i
// launch: at least one block with enough threads to cover all pixels

__device__ float gaussian(float x, float mean, float std_dev) {
    return (1.0f / (std_dev * sqrt(2.0f * M_PI))) * exp(-0.5f * pow((x - mean) / std_dev, 2.0f));
}

extern "C" __global__ void kernel_entry(int* old_labels, int num_pixels, int num_classes, float* proposal_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_pixels) return;

    int current_label = old_labels[idx];
    float max_prob = 0.0f;
    int new_label = current_label;

    for (int c = 0; c < num_classes; ++c) {
        float prob = gaussian(current_label, c, proposal_params[0]);
        if (prob > max_prob) {
            max_prob = prob;
            new_label = c;
        }
    }

    // Removed __syncthreads()
    old_labels[idx] = new_label;
}
