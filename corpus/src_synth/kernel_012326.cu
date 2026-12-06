// task: Membership test for an int, handling negative numbers.
// injection_type: oob_write

// args:   value_to_test (int), lower_bound (int), upper_bound (int)
// bounds: lower_bound <= upper_bound
// launch: grid-stride loop, all positive sizes

extern "C" __global__ void kernel_entry(int* output, int value_to_test, int lower_bound, int upper_bound) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= 0 && global_idx < gridDim.x * blockDim.x) {
        if (value_to_test >= lower_bound && value_to_test <= upper_bound) {
            output[global_idx] = 1; // Membership
        } else {
            output[global_idx + 1] = 0; // Out-of-bounds write
        }
    }
}
