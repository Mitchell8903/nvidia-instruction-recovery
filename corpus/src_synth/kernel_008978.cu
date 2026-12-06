// task: Filter out low-complexity regions from DNA sequence (char, in-place, simple sliding window)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* sequence, int length, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length - 3) return;

    // Calculate complexity score for the current window of size 4
    char a = sequence[idx];
    char b = sequence[idx + 1];
    char c = sequence[idx + 2];
    char d = sequence[idx + 3];

    float score = (a != b) + (b != c) + (c != d);

    // If the complexity score is below the threshold, set all characters in the window to N
    if (score < threshold) {
        sequence[idx] = 'N';
        sequence[idx + 1] = 'N'; // WAW race introduced here
        sequence[idx + 2] = 'N';
        sequence[idx + 3] = 'N';
    }
}
