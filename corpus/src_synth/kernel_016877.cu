// task: Compute 2D Forest Fire Model next state, distinguishing between initial fire and spread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input forest state, B - output forest state, w - width, h - height
// bounds: A and B are assumed to be large enough to handle dimensions w x h with padding
// launch: Grid stride loop for 2D processing

__device__ bool is_fire(char a) {
    return a == 'F';
}

__device__ char next_state(char current, char north, char south, char east, char west) {
    if (is_fire(current)) {
        return 'X'; // burnt
    } else if (north == 'F' || south == 'F' || east == 'F' || west == 'F') {
        return 'F'; // spread fire
    }
    return current; // no change
}

extern "C" __global__ void kernel_entry(char* A, char* B, int w, int h) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + blockIdx.y * blockDim.y * w;
    if (idx < (long long)h * w) {
        int x = idx % w;
        int y = idx / w;

        char north = (y > 0) ? A[(y - 1) * w + x] : ' ';
        char south = (y < h - 1) ? A[(y + 1) * w + x] : ' ';
        char east = (x < w - 1) ? A[y * w + (x + 1)] : ' ';
        char west = (x > 0) ? A[y * w + (x - 1)] : ' ';

        B[idx] = next_state(A[idx], north, south, east, west);
    }
}
