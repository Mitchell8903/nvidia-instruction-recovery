// task: Filter BAM records based on mapping quality (Q-score), in-place compaction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   char* bam_records - Pointer to the BAM records buffer.
// bounds: int num_records - Number of records in the BAM buffer.
// launch: 1 <= block_size <= 256, 1 <= grid_size <= 4096
extern "C" __global__ void kernel_entry(char* bam_records, int num_records) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_records) return;

    // Assuming each record is at least 32 bytes long and the Q-score is stored in the first byte.
    char q_score = bam_records[idx * 32];
    if (q_score < 30) { // Example threshold: only keep records with Q-score >= 30
        // Compact by shifting the record to the beginning of the buffer.
        for (int i = idx; i > 0; --i) {
            char* current_record = bam_records + i * 32;
            char* prev_record = bam_records + (i - 1) * 32;
            *current_record = '\0'; // Null-terminate the current record.
            *prev_record = *current_record; // Incorrectly write to the previous record
        }
        --num_records; // Decrease the count of valid records.
    }

    __syncthreads();
}
