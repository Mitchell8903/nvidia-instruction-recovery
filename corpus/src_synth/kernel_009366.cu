// task: Generate a consensus sequence from a set of overlapping reads.
// injection_type: safe

// args:   read_count: number of reads, read_length: length of each read, consensus_seq: output buffer for the consensus sequence
// bounds: read_count > 0, read_length > 0, sufficient space in consensus_seq to store the result
// launch: (read_count + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int* read_count, int* read_length, char** reads, char* consensus_seq) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= *read_count) return;

    const int seq_len = *read_length;
    char* curr_read = reads[gid];
    char consensus_char = 'N';

    for (int i = 0; i < seq_len; ++i) {
        char base = curr_read[i];
        if (base == 'A' || base == 'T' || base == 'C' || base == 'G') {
            consensus_char = base;
            break;
        }
    }

    consensus_seq[gid] = consensus_char;
}
