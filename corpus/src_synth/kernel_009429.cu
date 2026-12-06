// task: Recalibrate base quality scores using BQSR covariates.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   read_quality_scores (char*): input read quality scores
//         bqsr_covariates     (float*): input BQSR covariates
//         recalibrated_scores (char*): output recalibrated quality scores
// bounds: grid size matches the number of reads, block size matches the average number of bases per read
// launch: 1D grid, 1D block, no shared memory

__device__ float calculate_recalibration_factor(float covariate) {
    // Example recalibration factor calculation (simple example)
    return 1.0f / (covariate + 1.0f);
}

extern "C" __global__ void kernel_entry(char* read_quality_scores, float* bqsr_covariates, char* recalibrated_scores) {
    long long read_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (read_idx >= gridDim.x * blockDim.x) return;

    // Load quality scores and covariates
    char read_score = read_quality_scores[read_idx];
    float covariate = bqsr_covariates[read_idx];

    // Calculate recalibration factor
    float recalibration_factor = calculate_recalibration_factor(covariate);

    // Recalibrate quality score
    char recalibrated_score = static_cast<char>(static_cast<int>(read_score) * recalibration_factor);
    
    // Write back recalibrated score (WAW race injected here)
    recalibrated_scores[read_idx] = recalibrated_score;
}
