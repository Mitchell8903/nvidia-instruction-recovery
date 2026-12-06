// task: Identify portfolio paths that breach a specific loss threshold (boolean array).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_pathLosses: input array of loss values for each portfolio path, float*
//         d_breachFlags: output boolean array indicating breaches, char*
//         nPaths: number of portfolio paths, int
//         breachThreshold: threshold below which a path is considered to have breached, float
// bounds: 0 <= i < nPaths for valid indices into d_pathLosses and d_breachFlags
// launch: Grid stride loop; each thread handles one portfolio path

__device__ __forceinline__
void checkBreach(float loss, char* breachFlag, float threshold) {
    *breachFlag = (loss < threshold) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(const float* d_pathLosses, char* d_breachFlags, int nPaths, float breachThreshold) {
    const int pathIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pathIdx < nPaths) {
        checkBreach(d_pathLosses[pathIdx], &d_breachFlags[0], breachThreshold); // WAW data race
    }
}
