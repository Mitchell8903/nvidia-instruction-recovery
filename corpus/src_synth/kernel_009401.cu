// task: Determine the quality score distribution for a set of FASTQ files.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   quality_scores: char pointer to input quality scores
//         scores_count: int number of quality scores
// bounds: quality_scores points to valid memory, scores_count > 0
// launch: grid-stride loop with block size <= scores_count

__device__ int get_quality_score(char score) {
    return static_cast<int>(score - '!');
}

extern "C" __global__ void kernel_entry(const char* quality_scores, int scores_count, int* score_distribution) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= scores_count) {
        return;
    }

    char score_char = quality_scores[global_id];
    int score = get_quality_score(score_char);
    // Inject WAW race by removing atomicAdd and replacing with a plain write
    score_distribution[score] = 1; // Plain write instead of atomicAdd
}
