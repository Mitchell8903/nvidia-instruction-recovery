// task: Batch process `int8_t` status changes for N objects based on predefined rules (lookup table)
// injection_type: raw_data_race

// args:   statuses: Input array of int8_t statuses, rule_table: Lookup table of int8_t rules, output: Output array of int8_t statuses
// bounds: 0 <= status < 256 for all i in [0, N), 0 <= rule_table[i] < 256 for all i in [0, 256)
// launch: 1 block with N threads

extern "C" __global__ void kernel_entry(int8_t* statuses, int8_t* rule_table, int8_t* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const int8_t status = statuses[idx];
    if (status < 0 || status > 255) return; // Bounds check

    const int8_t new_status = rule_table[status];
    if (new_status < 0 || new_status > 255) return; // Bounds check

    output[idx] = new_status;
}
