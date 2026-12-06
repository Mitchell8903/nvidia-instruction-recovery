// task: 1D forward Haar DWT fused with element-wise multiplication (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input, 
    float* output, 
    float scale, 
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Forward Haar DWT transform
    int level = 0;
    while ((1 << level) <= N) {
        int parent_idx = idx >> (level + 1);
        int child_idx_0 = parent_idx * 2;
        int child_idx_1 = child_idx_0 + 1;

        float sum = input[child_idx_0] + input[child_idx_1];
        float diff = input[child_idx_0] - input[child_idx_1];

        if (idx % 2 == 0) {
            output[parent_idx] = scale * (sum / 2.0f); // WAW race here
        } else {
            output[parent_idx] = scale * (diff / 2.0f); // WAW race here
        }

        idx >>= 1;
        level++;
    }
}
