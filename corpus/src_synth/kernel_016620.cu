// task: Generate a `bool` flag indicating a critical event based on `float` random probability and `float` threshold.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   prob - float representing the probability of the event
//         thresh - float representing the threshold for the event
// bounds: 0 <= prob, thresh <= 1
// launch: grid-stride loop with dynamic shared memory

__device__ bool check_event(float prob, float thresh) {
    if (prob >= thresh) return true;
    return false;
}

extern "C" __global__ void kernel_entry(const float* probs, const float* threshs, bool* flags, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) {  // Out-of-bounds write vulnerability
        bool event_flag = check_event(probs[idx], threshs[idx]);
        flags[idx] = event_flag;
    }
}
