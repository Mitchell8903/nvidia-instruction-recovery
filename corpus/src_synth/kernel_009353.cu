// task: Map RNA-seq reads to transcripts and resolve multi-mapping reads.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   reads: device array of char* pointing to RNA-seq read sequences
//         lengths: device array of int containing lengths of each read
//         transcripts: device array of char* pointing to transcript sequences
//         tx_lengths: device array of int containing lengths of each transcript
//         read_count: number of reads
//         tx_count: number of transcripts
// bounds: read_count > 0, tx_count > 0
// launch: grid-stride loop over reads and transcripts

__device__ int find_max(int a, int b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(char** reads, int* lengths, char** transcripts, int* tx_lengths, int read_count, int tx_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= read_count) return;

    const char* read = reads[tid];
    int read_len = lengths[tid];

    // Initialize the best match
    int best_tx_id = -1;
    float best_score = -1.0f;

    for (int tx_id = 0; tx_id < tx_count; ++tx_id) {
        const char* tx = transcripts[tx_id];
        int tx_len = tx_lengths[tx_id];

        // Calculate the alignment score
        float score = 0.0f;
        for (int i = 0; i <= read_len && i <= tx_len; ++i) {  // Injection point: change '<' to '<='
            if (read[i] == tx[i]) {
                score += 1.0f;
            } else {
                score -= 0.5f;
            }
        }

        // Update the best match
        if (score > best_score) {
            best_tx_id = tx_id;
            best_score = score;
        }
    }

    // Output the result
    extern __shared__ int results[];
    results[threadIdx.x] = best_tx_id;
    __syncthreads();

    if (threadIdx.x == 0) {
        reads[tid] = reinterpret_cast<char*>(results);
    }
}
