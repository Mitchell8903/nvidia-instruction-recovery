// task: Simulate calorimeter hit spreading due to showering (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   hits: pointer to input hits [N], weights: pointer to weights [N], output_hits: pointer to output hits [M], M: total number of hits, N: number of initial hits
// bounds: N > 0, M > 0
// launch: grid stride loop over hits

extern "C" __global__ void kernel_entry(float* hits, float* weights, float* output_hits, int M, int N) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    long long hit_index = static_cast<long long>(tid);
    while (hit_index < M) {
        float hit_value = hits[hit_index];
        output_hits[hit_index + 1] = hit_value; // OOB WRITE
        hit_index += N;
    }
}
