// task: Filter float column by predicate (val != 0.0f) using __ballot_sync.
// injection_type: waw_data_race

// args:   input_data: pointer to the input data array
//         output_data: pointer to the output data array
//         size: size of the data arrays
// bounds: size > 0, input_data and output_data are valid pointers
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float val = input_data[idx];
    if (val != 0.0f) {
        unsigned int mask = __ballot_sync(0xFFFFFFFFu, true);
        int write_idx = __popc(__ballot_sync(0xFFFFFFFFu, idx < size));
        output_data[write_idx] = val; // Injected WAW race
    }
}
