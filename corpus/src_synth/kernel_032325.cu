// task: Perform Material Requirements Planning (MRP) level calculation (int, BOM explosion, sparse).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nParts - number of parts in the BOM
//         parentIndex - array of indices for each part's parent
//         quantityNeeded - array of quantities needed for each part
//         productionLeadTime - array of production lead times for each part
// bounds: nParts > 0, parentIndex[i] >= 0 && parentIndex[i] < i, quantityNeeded[i] >= 1, productionLeadTime[i] >= 0
// launch: 1 block per level in the BOM tree, grid size should be calculated based on the depth of the BOM tree

__device__ void calculateRequirements(int *requirements, int *parentIndex, int *quantityNeeded, int *productionLeadTime, int partId) {
    requirements[partId] = quantityNeeded[partId];
    for (int i = 0; parentIndex[i] != -1 && parentIndex[i] < partId; ++i) {
        if (requirements[parentIndex[i]] < requirements[partId]) {
            requirements[parentIndex[i]] += requirements[partId]; // Missing __syncthreads() here
        }
    }
}

extern "C" __global__ void kernel_entry(int *requirements, int *parentIndex, int *quantityNeeded, int *productionLeadTime, int nParts) {
    for (int partId = blockIdx.x; partId < nParts; partId += blockDim.x) {
        calculateRequirements(requirements, parentIndex, quantityNeeded, productionLeadTime, partId);
    }
}
