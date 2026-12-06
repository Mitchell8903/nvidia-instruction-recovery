// task: De-quantize `int8` Phred scores to `float` base quality scores.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   phred_scores (const int8_t*): pointer to input Phred scores, size [num_samples]
//         base_quality_scores (float*): pointer to output base quality scores, size [num_samples]
// bounds: num_samples > 0, phred_scores contains valid int8_t Phred values
// launch: grid-stride loop, block_size must be at least num_samples

__device__ float dequantize_phred(int8_t phred) {
    // De-quantize Phred score to base quality score
    return static_cast<float>(phred - 33);
}

extern "C" __global__ void kernel_entry(const int8_t* phred_scores, float* base_quality_scores, int num_samples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // De-quantize the Phred score to a base quality score
    base_quality_scores[idx] = dequantize_phred(phred_scores[idx]);
}
