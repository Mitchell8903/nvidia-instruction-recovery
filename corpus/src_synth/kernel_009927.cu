// task: Filter PSMs based on a multi-dimensional score threshold (float, `__match_any_sync`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   scores[][4]: float 4D array of scores; num_psms: int number of PSMs;
// bounds: num_psms > 0, scores dimensions match expected
// launch: grid-stride loop, full blocks

__device__ bool check_threshold(float score) {
    return score >= 0.5f;
}

extern "C" __global__ void kernel_entry(float* scores, int num_psms, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_psms) {
        bool valid = true;
        for (int i = 0; i < 4; ++i) {
            if (!check_threshold(scores[idx * 4 + i])) {
                valid = false;
                break;
            }
        }
        scores[idx] = __match_any_sync(0xFFFFFFFF, valid ? 1.0f : 0.0f);
    }
}
