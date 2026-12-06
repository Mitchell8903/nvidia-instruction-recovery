// task: SCC visited status management using int flags
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   sccVisitedStatus: int* to store SCC visited status, verticesCount: int number of vertices
// bounds: verticesCount > 0
// launch: grid-stride loop over vertices

__device__ __inline__ void initSccVisited(int* sccVisitedStatus, int verticesCount) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < verticesCount; i += blockDim.x * gridDim.x) {
        // WAW data race vulnerability introduced here
        sccVisitedStatus[i] = 1;
    }
}

extern "C" __global__ void kernel_entry(int* sccVisitedStatus, int verticesCount) {
    initSccVisited(sccVisitedStatus, verticesCount);
}
