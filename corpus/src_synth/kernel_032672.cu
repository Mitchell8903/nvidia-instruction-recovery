// task: Training data sampler (int, weighted random selection)
// injection_type: safe

// args:   indices: int pointer to input data, weights: float pointer to weights, output_indices: int pointer to output data, num_elements: int number of elements in the dataset, num_samples: int number of samples to select, seed: unsigned int random seed
// bounds: indices and weights have at least num_elements elements each. output_indices has space for num_samples elements.
// launch: gridDim.x * blockDim.x >= num_samples

extern "C" __global__ void kernel_entry(int* indices, float* weights, int* output_indices, int num_elements, int num_samples, unsigned int seed) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < num_samples) {
        // Initialize random number generator
        unsigned int state = seed + tid;

        // Select a sample using weighted random selection
        float cumulative_weight = 0.0f;
        for (int i = 0; i < num_elements; ++i) {
            cumulative_weight += weights[i];
            if (state * (1.0f / UINT_MAX) < cumulative_weight) {
                output_indices[tid] = indices[i];
                break;
            }
        }
    }
}
