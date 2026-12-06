// task: Apply a GROMACS-style constraint algorithm for virtual sites (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x:        [input] atom positions (nx, 3)
//         v:        [output] virtual site positions (nv, 3)
//         cidx:     [input] constraint indices (nc * 2, 3)
//         r0:       [input] constraint distances (nc)
//         nx:       [input] number of atoms
//         nv:       [input] number of virtual sites
//         nc:       [input] number of constraints
// bounds: 0 <= i < nx implies 0 <= cidx[i][0] < nx, 0 <= cidx[i][1] < nx
//         0 <= i < nv
// launch: grid-stride loop over virtual sites, block size can vary

__device__ float3 computeVirtualSite(const float3& pos1, const float3& pos2, float dist) {
    float3 diff = {pos2.x - pos1.x, pos2.y - pos1.y, pos2.z - pos1.z};
    float length = sqrtf(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
    float factor = (dist - length) / length;
    return {
        pos1.x + diff.x * factor,
        pos1.y + diff.y * factor,
        pos1.z + diff.z * factor
    };
}

extern "C" __global__ void kernel_entry(
    const float* x, float* v,
    const int* cidx, const float* r0,
    int nx, int nv, int nc) {
    int vs = blockIdx.x * blockDim.x + threadIdx.x;
    if (vs >= nv) return;

    for (int i = 0; i < nc; ++i) {
        int idx1 = cidx[i * 2];
        int idx2 = cidx[i * 2 + 1];

        float3 pos1 = {x[idx1 * 3], x[idx1 * 3 + 1], x[idx1 * 3 + 2]};
        float3 pos2 = {x[idx2 * 3], x[idx2 * 3 + 1], x[idx2 * 3 + 2]};
        float dist = r0[i];

        if (cidx[i * 2 + 2] == vs) {
            v[vs * 3]     += computeVirtualSite(pos1, pos2, dist).x;
            v[vs * 3 + 1] += computeVirtualSite(pos1, pos2, dist).y;
            v[vs * 3 + 2] += computeVirtualSite(pos1, pos2, dist).z;
        }
    }

    __syncthreads();
}
