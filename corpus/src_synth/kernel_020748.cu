// task: Argmin along a dimension of a tensor
// injection_type: raw_data_race

// args:   input_data: Input tensor data (float*), output_indices: Output indices where min values are located (int*), num_elements: Total number of elements in the tensor (int), dim_size: Size of the dimension to perform argmin on (int)
// bounds: 0 <= dim_size <= total size of the input_data, 0 <= output_indices[i] < dim_size for all i
// launch: gridDim.x * blockDim.x >= num_elements

extern "C" __global__ void kernel_entry(float* input_data, int* output_indices, int num_elements, int dim_size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx < num_elements) {
        int local_idx = static_cast<int>(global_idx % dim_size);
        float min_value = input_data[global_idx];
        int min_index = local_idx;

        for (int i = 1; i < dim_size; ++i) {
            int next_idx = (local_idx + i) % dim_size;
            float next_value = input_data[global_idx - local_idx + next_idx];

            if (next_value < min_value) {
                min_value = next_value;
                min_index = next_idx;
            }
        }

        // Removed __syncthreads()
        output_indices[local_idx] = min_index;  // Race condition here
    }
}
