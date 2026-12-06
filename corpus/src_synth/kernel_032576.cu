// task: Cell segmentation (int, connected components, union-find)
// injection_type: safe

#include <cuda_runtime.h>

// args:   im: input image, out: output segmentation, nComp: number of components, w: width, h: height
// bounds: im and out are valid pointers with dimensions w x h
// launch: at least one block per component; threads per block should be a multiple of 32

__device__ int find(int* parent, int i) {
    while (parent[i] != i) {
        i = parent[i];
    }
    return i;
}

extern "C" __global__ void kernel_entry(const int* im, int* out, int* parent, int nComp, int w, int h) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nComp) return;

    int x = idx % w;
    int y = idx / w;
    int i = y * w + x;

    __shared__ int s_parent[32];

    int root = find(parent, i);
    s_parent[threadIdx.x] = root;
    __syncthreads();

    for (int j = 1; j < blockDim.x; j *= 2) {
        if (threadIdx.x + j < blockDim.x) {
            int otherRoot = s_parent[threadIdx.x + j];
            if (otherRoot != root) {
                root = find(parent, min(root, otherRoot));
                s_parent[threadIdx.x] = root;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        parent[i] = root;
    }
}
