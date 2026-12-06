// task: Filter alignments based on sequence identity percentage.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(char* seq1, char* seq2, float* identities, int len1, int len2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(len1, len2)) {
        int identity_count = 0;
        for (int j = 0; j < max(len1, len2); ++j) {
            if (seq1[j] == seq2[j]) {
                ++identity_count;
            }
        }
        identities[i] = static_cast<float>(identity_count) / max(len1, len2);
    }
}
