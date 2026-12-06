// task: Update float flame positions by assigning best moth position for each flame
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *flames - pointer to array of flames (3D coordinates)
//         float *moths - pointer to array of moths (3D coordinates)
//         int numFlames - number of flames
//         int numMoths - number of moths
// bounds: numFlames > 0, numMoths > 0, both arrays are at least size numFlames * 3 and numMoths * 3
// launch: gridDim.x = (numFlames + blockDim.x - 1) / blockDim.x

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float *flames, float *moths, int numFlames, int numMoths) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numFlames) return;

    int bestMothIndex = 0;
    float minDistance = distance(flames[idx * 3], flames[idx * 3 + 1], flames[idx * 3 + 2],
                                 moths[bestMothIndex * 3], moths[bestMothIndex * 3 + 1], moths[bestMothIndex * 3 + 2]);

    for (int i = 1; i < numMoths; ++i) {
        float dist = distance(flames[idx * 3], flames[idx * 3 + 1], flames[idx * 3 + 2],
                             moths[i * 3], moths[i * 3 + 1], moths[i * 3 + 2]);
        if (dist < minDistance) {
            bestMothIndex = i;
            minDistance = dist;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    flames[idx * 3] = moths[bestMothIndex * 3];
    flames[idx * 3 + 1] = moths[bestMothIndex * 3 + 1];
    flames[idx * 3 + 2] = moths[bestMothIndex * 3 + 2];
}
