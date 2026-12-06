// task: Filter out PSMs based on the difference between XCorr and delta Cn (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : a / b;
}

extern "C" __global__ void kernel_entry(char* __restrict__ psm_data, float threshold, int num_psms) {
    const int psm_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (psm_id >= num_psms) return;

    // Assuming each PSM is represented by 3 floats in the array: XCorr, delta Cn, and some other data
    float xcorr = *(float*)(psm_data + psm_id * 12);
    float deltacn = *(float*)(psm_data + psm_id * 12 + 4);

    if (fabsf(xcorr - deltacn) > threshold) {
        // Introduce out-of-bounds read by shifting the index by +1
        float unused = *(float*)(psm_data + psm_id * 12 + 8);
        
        // Mark PSM as filtered by setting XCorr to a special value
        *(float*)(psm_data + psm_id * 12) = -1.0f;
    }
}
