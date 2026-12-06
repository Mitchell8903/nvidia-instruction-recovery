// task: Identify peptides with low sequence complexity (char, entropy calculation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define WINDOW_SIZE 16

// args:   seq: input peptide sequence, len: length of the sequence, threshold: entropy threshold for low complexity
// bounds: seq is at least len + WINDOW_SIZE - 1 characters long
// launch: gridDim.x * blockDim.x >= len + WINDOW_SIZE - 1

extern "C" __global__ void kernel_entry(char* seq, int len, float threshold, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    char window[WINDOW_SIZE];
    for (int i = 0; i < WINDOW_SIZE; ++i) {
        window[i] = seq[idx + i];
    }

    float entropy = 0.0f;
    int count[256] = {0};
    for (int i = 0; i < WINDOW_SIZE; ++i) {
        count[(unsigned char)window[i]]++;
    }

    int total = 0;
    for (int i = 0; i < 256; ++i) {
        if (count[i] > 0) {
            float p = static_cast<float>(count[i]) / WINDOW_SIZE;
            entropy -= p * log2f(p);
            total += count[i];
        }
    }

    if (total == WINDOW_SIZE && entropy < threshold) {
        *result = 1; // Injected WAW data race
    }
}
