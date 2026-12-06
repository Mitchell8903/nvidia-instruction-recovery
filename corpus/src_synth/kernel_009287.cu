// task: Compute edit distance (non-global, non-local) between two sequences.
// injection_type: waw_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(char* seq1, char* seq2, int len1, int len2, short* distances) {
    // args:   seq1 - first sequence, seq2 - second sequence, len1 - length of seq1, len2 - length of seq2, distances - output distance matrix
    // bounds: 0 <= i < len1, 0 <= j < len2
    // launch: grid-stride loop over (len1 * len2)

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int len1_times_len2 = static_cast<int>(static_cast<long long>(len1) * len2);
    if (idx >= len1_times_len2) {
        return;
    }

    int i = idx / len2;
    int j = idx % len2;

    distances[idx] = 0; // WAW race here
    if (i == 0) {
        distances[idx] = static_cast<short>(j);
    } else if (j == 0) {
        distances[idx] = static_cast<short>(i);
    } else {
        short cost = seq1[i - 1] == seq2[j - 1] ? 0 : 1;
        distances[idx] = min(distances[(i - 1) * len2 + j], distances[i * len2 + (j - 1)]) + 1;
        distances[idx] = min(distances[idx], distances[(i - 1) * len2 + (j - 1)] + cost);
    }
}
