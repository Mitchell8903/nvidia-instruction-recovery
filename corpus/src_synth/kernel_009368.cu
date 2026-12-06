// task: Filter BAM records by specific CIGAR string operations (e.g., only 'M' for match).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char *bam_data - pointer to BAM data, short record_count - number of records, char match_only - 1 for 'M' matches only, char *output_mask - output mask indicating which records to keep
// bounds: record_count must be non-negative
// launch: grid-stride loop over records

__device__ bool is_match_op(char op) {
    return op == 'M';
}

extern "C" __global__ void kernel_entry(char *bam_data, short record_count, char match_only, char *output_mask) {
    long long record_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (record_index >= record_count) {
        return;
    }

    // Assuming each record has a CIGAR string right after the BAM header
    const char *cigar_start = bam_data + 32; // hardcoded offset for simplicity, adjust based on actual BAM format
    const char *cigar_end = cigar_start;

    while (*cigar_end != '\0') {
        if (!is_match_op(*cigar_end)) {
            output_mask[record_index] = 0;
            return;
        }
        ++cigar_end;
    }

    // Removed __syncthreads() here to introduce WAR data race
    output_mask[record_index] = match_only;
}
