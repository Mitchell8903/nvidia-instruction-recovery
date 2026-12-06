// task: Identify illegal faces and add to a global work queue using atomics (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to the input data array of floats
//         output_queue: pointer to the output queue for illegal face indices
//         num_elements: number of elements in the input data array
// bounds: 0 <= idx < num_elements
// launch: gridDim.x * blockDim.x >= num_elements

extern "C" __global__ void kernel_entry(float* input_data, int* output_queue, int* write_idx, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Perform some operation to identify illegal faces
    float value = input_data[idx];
    bool is_illegal = value < 0.0f; // Example condition

    if (is_illegal) {
        int next_idx = atomicAdd(write_idx, 1); // Missing __syncthreads() here
        if (next_idx < num_elements) {
            output_queue[next_idx] = static_cast<int>(idx);
        }
    }
}
