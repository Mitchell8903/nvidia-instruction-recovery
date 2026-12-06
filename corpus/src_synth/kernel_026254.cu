// task: Evaluate log-likelihood for a Bayesian speech recognition model (float, HMM/RNN)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* emissions, float* log_probs, int* state_sequence, int num_frames, int num_states) {
    int frame = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame >= num_frames) return;

    int state = state_sequence[frame];
    if (state < 0 || state >= num_states) return;

    float emission = emissions[frame * num_states + state];
    log_probs[frame] = emission;
}
