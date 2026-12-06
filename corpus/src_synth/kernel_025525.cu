// task: Discretize numerical features (binning) (float to int)
// injection_type: war_data_race

// args:   in_data: input float data array, out_data: output integer data array, num_elements: number of elements to process
// bounds: 0 <= idx < num_elements
// launch: gridDim.x * blockDim.x >= num_elements

extern "C" __global__ void kernel_entry(float* in_data, int* out_data, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_elements) {
        return;
    }
    
    float value = in_data[idx];
    int bin = static_cast<int>(value);
    
    // Ensure bounds for output
    if (bin < 0 || bin > INT_MAX) {
        bin = 0; // Handle out-of-bounds cases appropriately
    }
    
    out_data[idx] = bin;
}
