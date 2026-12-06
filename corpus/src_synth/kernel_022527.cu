// task: Select next node using tournament selection from a subset of candidates (float).
// injection_type: divergent_thread

// args:   float *candidates - array of candidate fitness values, int *indices - array of indices corresponding to candidates, int nCandidates - number of candidates in the subset, int *selectedIndex - output index of the selected candidate
// bounds: nCandidates > 0, selectedIndex is writable
// launch: grid stride loop over all threads

extern "C" __global__ void kernel_entry(float *candidates, int *indices, int nCandidates, int *selectedIndex) {
    extern __shared__ float sharedCandidates[];
    extern __shared__ int sharedIndices[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    int globalIdx = bid * blockDim.x + tid;
    if (globalIdx < nCandidates) {
        sharedCandidates[tid] = candidates[globalIdx];
        sharedIndices[tid] = indices[globalIdx];
    } else {
        sharedCandidates[tid] = -1.0f; // Invalid value to ensure no read
        sharedIndices[tid] = -1;
    }
    __syncthreads();

    int parent = tid;
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && parent + stride < nCandidates) {
            if (sharedCandidates[parent] < sharedCandidates[parent + stride]) {
                parent += stride;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *selectedIndex = sharedIndices[parent];
    }
}
