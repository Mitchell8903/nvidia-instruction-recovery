// task: Convert RoI masks from logit to binary (float to bool)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   logit_masks: float* input logit masks, output_bin_mask: bool* output binary mask
// bounds: logit_masks points to a valid array of size gridDim.x * blockDim.x
// launch: (gridDim.x, 1, 1), (blockDim.x, 1, 1)
extern "C" __global__ void kernel_entry(float* logit_masks, bool* output_bin_mask) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= blockDim.x * gridDim.x) { // Change '<' to '<=' to introduce oob_write
        output_bin_mask[idx] = (logit_masks[idx] > 0.0f);
    }
}
