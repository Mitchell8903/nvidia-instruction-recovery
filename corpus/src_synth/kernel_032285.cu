// task: Optimize cross-docking locations (float, minimize transfer distances, heuristic).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    float min_distance = __FLT_MAX__;
    int best_location = -1;

    for (int i = 0; i <= N; ++i) { // Injection: change '<' to '<='
        float distance = input[idx] - input[i]; // Injection: change 'i' to 'i + 1'
        if (distance < min_distance) {
            min_distance = distance;
            best_location = i;
        }
    }

    output[idx] = static_cast<float>(best_location);
}
