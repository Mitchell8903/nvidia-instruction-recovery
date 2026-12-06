// task: Perform a 3D image segmentation of a porous material (int8, watershed algorithm)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input volume data, out: output segmentation result, seedVol: watershed seeds
// bounds: in and out have the same dimensions [nx, ny, nz], seedVol has the same dimensions but is unsigned int
// launch: threads per block: 8x8x1, grid size determined by nx/8, ny/8, nz (rounded up)
extern "C" __global__ void kernel_entry(int* in, int* out, unsigned int* seedVol, int nx, int ny, int nz) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = 0;

    const long long idx = ((long long)nz * ny + ny * blockIdx.y + blockIdx.z) * nx + blockIdx.x * blockDim.x + tx;
    if (idx >= nx * ny * nz) return;

    __shared__ unsigned int s_seedVol[8][8];
    s_seedVol[ty][tx] = seedVol[idx];
    __syncthreads();

    const int px = idx % nx;
    const int py = (idx / nx) % ny;
    const int pz = idx / (nx * ny);

    // Simple watershed algorithm, only considering 6 neighbors
    if (s_seedVol[ty][tx] == 0) {
        int minDist = INT_MAX;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dz == 0 && dy == 0 && dx == 0) continue;
                    const int nx_idx = px + dx;
                    const int ny_idx = py + dy;
                    const int nz_idx = pz + dz;

                    if (nx_idx >= 0 && nx_idx < nx && ny_idx >= 0 && ny_idx < ny && nz_idx >= 0 && nz_idx < nz) {
                        const long long nidx = ((long long)nz * ny + ny_idx * nx + nx_idx) * nz + nz_idx;
                        const int val = in[nidx];
                        if (val < minDist) {
                            minDist = val;
                        }
                    }
                }
            }
        }

        out[idx] = minDist;
    } else {
        out[idx] = s_seedVol[ty][tx];
    }
}
