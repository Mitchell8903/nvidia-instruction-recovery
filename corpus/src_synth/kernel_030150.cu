// task: Mark existing tetrahedra for deletion around a newly inserted point (float)
// injection_type: raw_data_race

// args:   float newPoint[3], float *tetrahedrons, int numTetrahedrons
// bounds: tetrahedrons[i][0] to tetrahedrons[i][11] are valid floats for each i from 0 to numTetrahedrons - 1
// launch: grid-stride loop with numTetrahedrons blocks, one thread per tetrahedron

#include <cuda_runtime.h>

__device__ float distance2(float3 p1, float3 p2) {
    return (p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y) + (p1.z - p2.z) * (p1.z - p2.z);
}

extern "C" __global__ void kernel_entry(float3 newPoint, float* tetrahedrons, char* deletions, int numTetrahedrons) {
    long long tid = blockIdx.x;
    if (tid >= numTetrahedrons) return;

    float3 p0 = make_float3(tetrahedrons[tid * 12], tetrahedrons[tid * 12 + 1], tetrahedrons[tid * 12 + 2]);
    float3 p1 = make_float3(tetrahedrons[tid * 12 + 3], tetrahedrons[tid * 12 + 4], tetrahedrons[tid * 12 + 5]);
    float3 p2 = make_float3(tetrahedrons[tid * 12 + 6], tetrahedrons[tid * 12 + 7], tetrahedrons[tid * 12 + 8]);
    float3 p3 = make_float3(tetrahedrons[tid * 12 + 9], tetrahedrons[tid * 12 + 10], tetrahedrons[tid * 12 + 11]);

    // Removed __syncthreads() here to introduce a raw data race
    float dist0 = distance2(newPoint, p0);
    float dist1 = distance2(newPoint, p1);
    float dist2 = distance2(newPoint, p2);
    float dist3 = distance2(newPoint, p3);

    __syncthreads();

    if (dist0 < 0.1f || dist1 < 0.1f || dist2 < 0.1f || dist3 < 0.1f) {
        deletions[tid] = 1;
    } else {
        deletions[tid] = 0;
    }

    __syncthreads();
}
