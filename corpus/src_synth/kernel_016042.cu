// task: In-place update of atmospheric trace gas concentration using chemical reaction terms (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inConc - input concentration array [N]
//         outConc - output concentration array [N], must be same size as inConc
//         rates - reaction rate constants [M], where M is number of reactions
//         N - number of atmospheric cells, positive integer
//         M - number of chemical reactions, positive integer
// launch: grid-stride loop over all cells and reactions
extern "C" __global__ void kernel_entry(float* inConc, float* outConc, const float* rates, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float cellConc = inConc[idx];
    for (int j = 0; j < M; ++j) {
        outConc[idx] += rates[j] * cellConc; // Removed __syncthreads()
    }
}
