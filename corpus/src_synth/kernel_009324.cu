// task: Apply a depth filter to variants in a VCF block based on `DP` field.
// injection_type: safe

#include <cuda_runtime.h>

// args:   vcf_data - pointer to the VCF data buffer (char*)
//        dp_field_offset - offset of the DP field within each record in bytes (int)
//        min_dp - minimum depth threshold (int)
// bounds: max_records_per_block - maximum number of records per block (int)
// launch: blocks_per_grid - number of blocks to launch, grid_stride loops
extern "C" __global__ void kernel_entry(char* vcf_data, int dp_field_offset, int min_dp, int max_records_per_block) {
    const int record_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (record_idx >= max_records_per_block) return;

    char* record_ptr = vcf_data + record_idx * max_records_per_block;

    // Find the DP field
    char* dp_field_start = record_ptr + dp_field_offset;
    while (*dp_field_start != '\0' && *dp_field_start != ':') {
        ++dp_field_start;
    }
    if (*dp_field_start == '\0') return; // DP field not found

    dp_field_start++; // Move past the colon
    int record_dp = 0;
    while (*dp_field_start >= '0' && *dp_field_start <= '9') {
        record_dp = record_dp * 10 + (*dp_field_start - '0');
        ++dp_field_start;
    }

    if (record_dp < min_dp) {
        // Set the DP field to 0
        char* dp_field_end = record_ptr + max_records_per_block - 1;
        while (*dp_field_end != '\t' && *dp_field_end != '\n') --dp_field_end;
        ++dp_field_end; // Move past the tab or newline
        char* dp_field_start_reset = dp_field_start;
        while (dp_field_start_reset < dp_field_end) {
            *dp_field_start_reset++ = '0';
        }
    }
}
