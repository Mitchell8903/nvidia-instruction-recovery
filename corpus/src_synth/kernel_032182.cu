// task: Forecast inventory requirements (int, based on BOM explosion, sparse ops).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bom: base material order matrix (int), n: number of materials, m: number of orders
// bounds: bom[i][j] >= 0, n > 0, m > 0
// launch: 1 block, 1 thread

__device__ int forecastRequirement(int* bom, int n, int m) {
    __shared__ int sharedBom[256];
    int index = threadIdx.x;
    
    if (index < m * n) {
        sharedBom[index] = bom[index];
    }
    __syncthreads();
    
    int requirement = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int itemIndex = i * n + j;
            if (itemIndex < m * n) {
                requirement += sharedBom[itemIndex];
            }
        }
    }
    
    return requirement;
}

extern "C" __global__ void kernel_entry(int* bom, int n, int m, int* result) {
    *result = forecastRequirement(bom, n, m);
}
