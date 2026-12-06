// task: Count reads overlapping specific genomic features (e.g., exons, introns).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   reads_start: array of starting positions for each read
//         reads_end: array of ending positions for each read
//         features_start: array of starting positions for each genomic feature
//         features_end: array of ending positions for each genomic feature
//         num_reads: number of reads
//         num_features: number of genomic features
// bounds: 0 <= reads_start[i] <= reads_end[i]
//         0 <= features_start[j] <= features_end[j]
// launch: threads per block = 256, grid size varies

extern "C" __global__ void kernel_entry(
    const int* reads_start,
    const int* reads_end,
    const int* features_start,
    const int* features_end,
    int* feature_counts,
    int num_reads,
    int num_features
) {
    long long read_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (read_id >= num_reads) return;

    for (int feature_id = 0; feature_id <= num_features; ++feature_id) { // Change '<' to '<='
        if (reads_end[read_id] < features_start[feature_id] || reads_start[read_id] > features_end[feature_id]) continue;

        atomicAdd(&feature_counts[feature_id], 1);
    }
}
