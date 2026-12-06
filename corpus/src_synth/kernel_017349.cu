// task: Convert float to int8 with clamping (float input, int8 output, max/min values)
// injection_type: waw_data_race

// args:   input: float* - input array, min_val: int - minimum value, max_val: int - maximum value, output: char* - output array
// bounds: input size must be grid.x * block.x, output size must be equal to input size
// launch: (input_size + 255) / 256

extern "C" __global__ void kernel_entry(float* input, int min_val, int max_val, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float val = input[idx];
    int8_t clamped_val = static_cast<int8_t>(val);
    if (clamped_val < min_val) clamped_val = min_val;
    else if (clamped_val > max_val) clamped_val = max_val;

    output[idx] = static_cast<char>(threadIdx.x); // Injected WAW race
}
