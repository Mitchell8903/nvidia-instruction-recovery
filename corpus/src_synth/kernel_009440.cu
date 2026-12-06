// task: Generate a list of unique CIGAR strings from a BAM file.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* bam_data, char** cigar_strings, int num_reads, int max_cigar_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_reads) return;

    // Bounds check for cigar strings
    if (cigar_strings[idx] == nullptr || cigar_strings[idx] < bam_data || cigar_strings[idx] > bam_data + 2097152) {
        return;
    }

    int cigar_length = 0;
    const char* read_start = bam_data + idx * 1024; // Assuming each read is at most 1024 bytes
    while (cigar_length < max_cigar_length && *read_start != '\0') {
        cigar_strings[idx][cigar_length] = *read_start;
        cigar_length++;
        read_start++;
    }
    cigar_strings[idx][cigar_length + 1] = '\0'; // Out-of-bounds write
}
