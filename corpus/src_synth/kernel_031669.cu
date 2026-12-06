// task: Voltage regulation control (tap changer positions, int values)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   taps[0]: current position, taps[1]: target position, taps[2]-taps[n]: valid tap positions
// bounds: taps array size >= n+3
// launch: 1 block, (n+2)/blockSize + 1 threads

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(int* taps, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n + 2) {
        return;
    }
    
    int currentPos = taps[idx];
    int targetPos = taps[n];
    int minPos = taps[n + 1];
    int maxPos = taps[n + 2];
    
    __syncthreads(); // Missing syncthreads here
    
    int newPos = clamp(currentPos + (targetPos - currentPos) / (n + 1), minPos, maxPos);
    taps[idx] = newPos;
}
