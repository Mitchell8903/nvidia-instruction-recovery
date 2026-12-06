// task: Agent state transition with probabilistic rule using random number (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   state: current agent state (int), threshold: int probability threshold, rand_val: random value generated on the host
// bounds: state is between 0 and 2, threshold is between 0 and 100, rand_val is a valid integer
// launch: grid-stride loop over states

__device__ __forceinline__ void transition(int& state, int threshold, int rand_val) {
    if (rand_val < threshold) {
        switch (state) {
            case 0:
                state = 1;
                break;
            case 1:
                state = 2;
                break;
            case 2:
                state = 0;
                break;
            default:
                // Bounds check
                if (state != 0 && state != 1 && state != 2) {
                    state = 0; // Default to state 0 if out of bounds
                }
                break;
        }
    }
}

extern "C" __global__ void kernel_entry(int* states, int threshold, int rand_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        transition(states[idx], threshold, rand_val);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce divergence
    }
}
