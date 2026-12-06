// task: Perform one iteration of Jacobi method for Implicit FDM scheme (float).
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(int grid_size, float* input_data, float* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        // Bounds check for access to shared memory
        if (idx > 0 && idx < grid_size - 1) {
            output_data[idx] = 0.5f * (input_data[idx - 1] + input_data[idx + 1]);
        } else {
            output_data[idx] = input_data[idx];
        }
    }
}
