// task: PageRank contribution aggregation using double atomicAdd
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n (number of nodes), inlinks (array of linked node indices for each node), outdegrees (array of outdegrees for each node), contributions (input array of contributions), result (output array to store final PageRank)
// bounds: n > 0, inlinks[i] < n for all i, outdegrees[i] > 0 for all i
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int n, int* inlinks, int* outdegrees, double* contributions, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int i = 0; i < outdegrees[idx]; ++i) {
        int linkedIdx = inlinks[idx * outdegrees[idx] + i];
        double value = atomicAdd(&result[linkedIdx], contributions[idx]);
        sum += value;
    }
    atomicAdd(&result[idx], -sum);
}
