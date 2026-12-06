// task: Connected Components Labeling (2-pass, union-find, single kernel first pass)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* labels,
    const char* input,
    int width, int height,
    long long idx) {
    
    long long x = idx % width;
    long long y = idx / width;

    if (x > 0 && input[idx - 1] != 0) { // Left
        int leftLabel = labels[idx - 1];
        __syncthreads();
        if (leftLabel != 0) {
            labels[idx] = leftLabel;
        }
    }

    if (y > 0 && input[idx - width] != 0) { // Up
        int upLabel = labels[idx - width];
        __syncthreads();
        if (upLabel != 0) {
            labels[idx] = upLabel;
        }
    }

    __syncthreads();

    if (input[idx] != 0 && labels[idx] == 0) { // Labeling
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        labels[idx] = idx + 1; // Simple union-find without compression for now
    }

    __syncthreads();

    if (x > 0 && input[idx - 1] != 0) { // Left again to propagate labels
        int leftLabel = labels[idx - 1];
        __syncthreads();
        if (leftLabel != 0) {
            labels[idx] = leftLabel;
        }
    }

    if (y > 0 && input[idx - width] != 0) { // Up again to propagate labels
        int upLabel = labels[idx - width];
        __syncthreads();
        if (upLabel != 0) {
            labels[idx] = upLabel;
        }
    }
}
