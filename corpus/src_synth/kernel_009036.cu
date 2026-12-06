// task: Batched computation of DNA nucleotide frequencies (float, per sequence, A,C,G,T counts)
// injection_type: safe

// args:   sequences: array of DNA sequences, lengths: array of sequence lengths, counts: output array for nucleotide counts
// bounds: sequences[i] points to a null-terminated string; lengths[i] is the length of sequences[i]; 0 <= i < N
// launch:<<<N, 1>>>(sequences, lengths, counts)

extern "C" __global__ void kernel_entry(const char** sequences, const int* lengths, float* counts) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lengths[0]) return;

    const char* seq = sequences[idx];
    const int len = lengths[idx];

    unsigned int acgt_counts[4] = {0};
    
    for (int i = 0; i < len; ++i) {
        switch (seq[i]) {
            case 'A': acgt_counts[0]++; break;
            case 'C': acgt_counts[1]++; break;
            case 'G': acgt_counts[2]++; break;
            case 'T': acgt_counts[3]++; break;
        }
    }

    counts[idx * 4 + 0] = static_cast<float>(acgt_counts[0]);
    counts[idx * 4 + 1] = static_cast<float>(acgt_counts[1]);
    counts[idx * 4 + 2] = static_cast<float>(acgt_counts[2]);
    counts[idx * 4 + 3] = static_cast<float>(acgt_counts[3]);
}
