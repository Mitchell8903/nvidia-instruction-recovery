// task: Filter reads by minimum length, in-place compaction.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(char *input, char *output, int minLength) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < minLength) {
        output[idx] = input[idx];  // Race condition here
    }
}
