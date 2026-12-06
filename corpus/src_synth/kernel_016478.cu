// task: Record agent decision history for policy learning (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   decision_history: float* - array to store decision history
// bounds: none, assumes decision_history is allocated and large enough
// launch: grid-stride loop over all threads, no block synchronization required

__device__ void record_decision(float* decision_history, int decision, int index) {
    if (index >= 0 && index < blockDim.x * blockIdx.x + threadIdx.x) {
        decision_history[index] = static_cast<float>(decision);
    }
}

extern "C" __global__ void kernel_entry(float* decision_history, int decision) {
    record_decision(decision_history, decision, blockIdx.x * blockDim.x + threadIdx.x);
}
