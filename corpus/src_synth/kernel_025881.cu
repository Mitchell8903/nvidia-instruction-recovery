// task: Generate random floats and use them to select an element from a probability distribution table.
// injection_type: safe

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* rand_nums, float* dist_table, char* selected_elements, int num_samples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float random_value = rand_nums[idx];
    float cumulative_prob = 0.0f;
    char selected_element = 0;

    for (int i = 0; i < 256; ++i) {
        cumulative_prob += dist_table[i];
        if (random_value <= cumulative_prob) {
            selected_element = i;
            break;
        }
    }

    selected_elements[idx] = selected_element;
}
