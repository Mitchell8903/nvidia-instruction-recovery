// task: RC4 stream generation (PRGA phase, single thread)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* state, int keyLength, char* output, int outputLength) {
    // RC4 PRGA phase
    int i = 0;
    int j = 0;

    for (int n = 0; n < outputLength; ++n) {
        i = (i + 1) % 256;
        j = (j + state[i]) % 256;

        // Swap
        char temp = state[i];
        state[i] = state[j];
        state[j] = temp;

        output[n] = state[(state[i] + state[j]) % 256];
    }
}
