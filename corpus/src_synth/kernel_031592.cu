// task: Generator tripping simulation (removing generator contributions, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int* indices, float* results, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float value = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (indices[i] == idx) {
            value += data[i];
        }
    }
    // Remove __syncthreads()
    results[idx] = value; // WAR data race vulnerability
}
