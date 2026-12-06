// task: Pre-process text-based observations using one-hot encoding (char, int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* observations,
    int observation_count,
    const char* vocabulary,
    int vocab_size,
    float* one_hot_encoded
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= observation_count) return;

    const char* obs = observations + tid;
    int obs_len = 0;
    while (obs[obs_len] != '\0' && obs[obs_len] != ' ') obs_len++;

    float* output = one_hot_encoded + tid * vocab_size;
    for (int i = 0; i < vocab_size; ++i) {
        output[i] = 0.0f;
    }

    for (int i = 0; i <= obs_len; ++i) { // Change from "<" to "<="
        int index = -1;
        for (int j = 0; j < vocab_size; ++j) {
            if (obs[i] == vocabulary[j]) {
                index = j;
                break;
            }
        }
        if (index != -1) {
            output[index] = 1.0f;
        }
    }
}
